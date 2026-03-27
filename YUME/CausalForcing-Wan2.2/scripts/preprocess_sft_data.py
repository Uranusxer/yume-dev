#!/usr/bin/env python3
"""
SFT 数据预处理脚本（CPU only，不做 VAE 编码）

功能：
  1. 将 60s 视频切成 121 帧 (5.04s@24fps) 的 clip（可配置帧数）
  2. 从相机外参矩阵计算 per-latent-frame action 标签
  3. 统计 action 分布，计算 per-clip 采样权重（稀有 action 权重更高）
  4. 按比例划分 stage，生成独立 manifest

输入格式：

  A) --mode raw: 原始 60s 视频 + npz 轨迹
     videos/{seg_id}.mp4          (1800帧)
     trajectories/{seg_id}.npz    (含 'extrinsic', (N,4,4))

  B) --mode full_mp4: 从已有 full_mp4 目录 + npz
     full_mp4/{seg_id}/{seg_id}.mp4   (1800帧完整视频)
     trajectories/{seg_id}.npz

输出：
  output_dir/
    clips/                     ← 121帧 mp4 clip (可选 resize)
      {seg_id}_f{start}-{end}.mp4
      {seg_id}_f{start}-{end}.npy
    manifest_stage0.json       ← Stage 0 (SFT) 训练用
    manifest_stage1.json       ← Stage 1
    manifest_stage2.json       ← Stage 2
    manifest_stage3.json       ← Stage 3
    stats.json                 ← 全局 action 统计

用法：
    python scripts/preprocess_sft_data.py \
        --mode raw \
        --video_dir /path/to/videos \
        --npz_dir /path/to/trajectories \
        --output_dir data/sft_720p \
        --clip_frames 121 \
        --resolution 704 1280 \
        --stage_ratios 0.4 0.2 0.2 0.2 \
        --num_workers 16
"""
import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.action_utils import (
    ACTION_TO_IDX,
    ACTION_VOCAB,
    IDX_TO_ACTION,
    compute_actions_for_clip,
)


# ============================================================
# 视频切片
# ============================================================

def cut_video_to_clips(video_path, extrinsic, segment_id, clip_dir,
                       clip_frames=121, stride=121, target_fps=24,
                       resolution=None):
    """将一个长视频切成 clip_frames 帧的片段。

    Returns:
        list of dict: 每个 clip 的信息
    """
    try:
        from decord import VideoReader, cpu as decord_cpu
        vr = VideoReader(video_path, ctx=decord_cpu(0))
        total_frames = len(vr)
        use_decord = True
    except ImportError:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        use_decord = False

    num_ext = extrinsic.shape[0]
    usable = min(total_frames, num_ext)

    if usable < clip_frames:
        if not use_decord:
            cap.release()
        return []

    clips = []

    for start in range(0, usable - clip_frames + 1, stride):
        end = start + clip_frames
        clip_name = f"{segment_id}_f{start:07d}-{end:07d}"
        mp4_path = os.path.join(clip_dir, f"{clip_name}.mp4")
        npy_path = os.path.join(clip_dir, f"{clip_name}.npy")

        clip_ext = extrinsic[start:end]

        if not os.path.exists(mp4_path):
            # 读帧
            if use_decord:
                frames = vr.get_batch(list(range(start, end))).asnumpy()
            else:
                frames_list = []
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                for _ in range(clip_frames):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames_list.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(frames_list) < clip_frames:
                    continue
                frames = np.stack(frames_list)

            # Resize
            if resolution is not None:
                h_t, w_t = resolution
                resized = np.empty((clip_frames, h_t, w_t, 3), dtype=np.uint8)
                for i, f in enumerate(frames):
                    resized[i] = cv2.resize(
                        f, (w_t, h_t), interpolation=cv2.INTER_LANCZOS4
                    )
                frames = resized

            # Write mp4
            h, w = frames.shape[1], frames.shape[2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(mp4_path, fourcc, target_fps, (w, h))
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()

        # Save extrinsic
        if not os.path.exists(npy_path):
            np.save(npy_path, clip_ext)

        clips.append({
            "clip_name": clip_name,
            "mp4_path": os.path.abspath(mp4_path),
            "npy_path": os.path.abspath(npy_path),
            "segment_id": segment_id,
            "start_frame": start,
        })

    if not use_decord:
        cap.release()
    return clips


def _worker_cut(args_tuple):
    """Parallel worker for cutting videos."""
    (video_path, npz_path, segment_id, clip_dir,
     clip_frames, stride, target_fps, resolution) = args_tuple
    try:
        data = np.load(npz_path)
        key = "extrinsic" if "extrinsic" in data else list(data.keys())[0]
        ext = data[key]
        clips = cut_video_to_clips(
            video_path, ext, segment_id, clip_dir,
            clip_frames=clip_frames, stride=stride,
            target_fps=target_fps, resolution=resolution,
        )
        return segment_id, clips, None
    except Exception as e:
        return segment_id, [], str(e)


# ============================================================
# 收集已有 clip（full_mp4 模式不切片，直接用已有 mp4）
# ============================================================

def scan_full_mp4(full_mp4_dir, npz_dir):
    """扫描 full_mp4/{seg_id}/{seg_id}.mp4 和对应 npz。"""
    video_map = {}
    for seg_dir in Path(full_mp4_dir).iterdir():
        if not seg_dir.is_dir():
            continue
        seg_id = seg_dir.name
        mp4 = seg_dir / f"{seg_id}.mp4"
        if mp4.exists():
            video_map[seg_id] = str(mp4)

    npz_map = {}
    for f in Path(npz_dir).rglob("*.npz"):
        npz_map[f.stem] = str(f)

    return video_map, npz_map


# ============================================================
# Action 计算 + 统计
# ============================================================

def compute_all_actions(clips, frame_interval=4, num_actions=31,
                        move_threshold=0.01, rot_threshold_deg=1.0):
    """为所有 clip 计算 action 序列。"""
    for clip in tqdm(clips, desc="计算 action"):
        npy_path = clip.get("npy_path")
        if npy_path and os.path.exists(npy_path):
            ext = np.load(npy_path)
            if isinstance(ext, np.lib.npyio.NpzFile):
                key = "extrinsic" if "extrinsic" in ext else list(ext.keys())[0]
                ext = ext[key]
            action_strings = compute_actions_for_clip(
                ext,
                frame_interval=frame_interval,
                num_actions=num_actions,
                move_threshold=move_threshold,
                rot_threshold_deg=rot_threshold_deg,
            )
            clip["actions"] = [
                ACTION_TO_IDX.get(a, ACTION_TO_IDX["IDLE"])
                for a in action_strings
            ]
        else:
            clip["actions"] = [ACTION_TO_IDX["IDLE"]] * num_actions


def compute_action_stats(clips):
    """统计全局 action 分布，计算 per-clip 采样权重。

    权重策略: clip_weight = mean(1/freq(a_i)) 使稀有 action 的 clip 被更多采样。
    最终归一化使 mean(weight) = 1.0。
    """
    # 全局 action 频率
    global_counter = Counter()
    for clip in clips:
        global_counter.update(clip["actions"])
    total_actions = sum(global_counter.values())

    # Action 频率 (避免除零)
    action_freq = {}
    for idx in range(len(ACTION_VOCAB)):
        count = global_counter.get(idx, 0)
        action_freq[idx] = count / total_actions if count > 0 else 1e-6

    # Per-clip 采样权重
    for clip in clips:
        inv_freqs = [1.0 / action_freq[a] for a in clip["actions"]]
        clip["sample_weight"] = sum(inv_freqs) / len(inv_freqs)

    # 归一化: mean(weight) = 1.0
    if clips:
        mean_w = sum(c["sample_weight"] for c in clips) / len(clips)
        if mean_w > 0:
            for clip in clips:
                clip["sample_weight"] /= mean_w

    # Per-clip action 分布 (可选，用于分析)
    for clip in clips:
        counter = Counter(clip["actions"])
        clip["action_stats"] = {
            IDX_TO_ACTION[k]: v for k, v in counter.most_common()
        }

    return global_counter, action_freq


# ============================================================
# Stage 划分
# ============================================================

def split_stages(clips, ratios, seed=42):
    """按比例划分 stage，同一 segment_id 的 clip 不会跨 stage。

    Args:
        clips: list of clip dicts (需含 segment_id)
        ratios: list of float, e.g. [0.4, 0.2, 0.2, 0.2]
        seed: random seed

    Returns:
        dict: {stage_name: [clips]}
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, f"Ratios must sum to 1.0, got {sum(ratios)}"

    # 按 segment_id 分组
    seg_to_clips = {}
    for clip in clips:
        sid = clip.get("segment_id", clip["clip_name"])
        seg_to_clips.setdefault(sid, []).append(clip)

    seg_ids = sorted(seg_to_clips.keys())
    rng = random.Random(seed)
    rng.shuffle(seg_ids)

    # 按 segment 数量分配（而非 clip 数量，保证同一视频的 clip 在同一 stage）
    total_segs = len(seg_ids)
    stage_names = [f"stage{i}" for i in range(len(ratios))]
    stages = {name: [] for name in stage_names}

    cursor = 0
    for i, (name, ratio) in enumerate(zip(stage_names, ratios)):
        if i == len(ratios) - 1:
            # 最后一个 stage 拿剩余所有
            count = total_segs - cursor
        else:
            count = max(1, round(ratio * total_segs))
        for sid in seg_ids[cursor: cursor + count]:
            stages[name].extend(seg_to_clips[sid])
        cursor += count

    return stages


# ============================================================
# Manifest 保存
# ============================================================

def save_manifest(clips, path, stage_name=""):
    """保存 manifest JSON。"""
    manifest = []
    for clip in clips:
        manifest.append({
            "mp4_path": clip["mp4_path"],
            "prompt": clip.get("prompt", ""),
            "actions": clip["actions"],
            "sample_weight": round(clip.get("sample_weight", 1.0), 4),
        })

    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"  {stage_name}: {len(manifest)} clips -> {path}")


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="SFT 数据预处理: 视频切片 + action 计算 + 平衡采样 + stage 划分"
    )
    # 模式
    parser.add_argument("--mode", type=str, choices=["raw", "full_mp4"],
                        required=True,
                        help="raw: 从原始视频+npz; full_mp4: 从已有 full_mp4 目录+npz")

    # 输入
    parser.add_argument("--video_dir", type=str, default=None,
                        help="[raw] 视频目录")
    parser.add_argument("--full_mp4_dir", type=str, default=None,
                        help="[full_mp4] full_mp4/{seg_id}/{seg_id}.mp4 目录")
    parser.add_argument("--npz_dir", type=str, default=None,
                        help="npz 轨迹目录")

    # 输出
    parser.add_argument("--output_dir", type=str, required=True)

    # 视频参数
    parser.add_argument("--clip_frames", type=int, default=121,
                        help="每 clip 帧数 (121=4*30+1, Wan2.2 默认)")
    parser.add_argument("--stride", type=int, default=0,
                        help="切片步长 (0 = 等于 clip_frames, 即不重叠)")
    parser.add_argument("--resolution", type=int, nargs=2, default=None,
                        metavar=("H", "W"),
                        help="目标分辨率 e.g. 704 1280 (不设则保持原始)")
    parser.add_argument("--target_fps", type=int, default=24)

    # Action 参数
    parser.add_argument("--frame_interval", type=int, default=4,
                        help="每个 action 对应的视频帧数 (4=VAE temporal stride)")
    parser.add_argument("--num_actions", type=int, default=31,
                        help="输出 action 数 (31=latent frames for 121 video frames)")
    parser.add_argument("--move_threshold", type=float, default=0.01)
    parser.add_argument("--rot_threshold_deg", type=float, default=1.0)

    # Stage 划分
    parser.add_argument("--stage_ratios", type=float, nargs="+",
                        default=[0.4, 0.2, 0.2, 0.2],
                        help="各 stage 比例 (默认 0.4/0.2/0.2/0.2)")
    parser.add_argument("--seed", type=int, default=42)

    # Prompt
    parser.add_argument("--default_prompt", type=str,
                        default="a first-person view walking through a scene")
    parser.add_argument("--prompt_csv", type=str, default=None,
                        help="CSV 文件, 含 segment_id 和 caption 列 (可选)")

    # 并行
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--max_clips", type=int, default=-1)

    args = parser.parse_args()

    if args.stride == 0:
        args.stride = args.clip_frames

    os.makedirs(args.output_dir, exist_ok=True)
    clip_dir = os.path.join(args.output_dir, "clips")
    os.makedirs(clip_dir, exist_ok=True)

    resolution = tuple(args.resolution) if args.resolution else None

    # --- Load prompt CSV if provided ---
    prompt_map = {}
    if args.prompt_csv:
        import csv
        with open(args.prompt_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = row.get("segment_id", row.get("id", ""))
                caption = row.get("caption", row.get("prompt", ""))
                if sid and caption:
                    prompt_map[sid] = caption

    # ==========================================================
    # Phase 1: 收集 / 切片
    # ==========================================================
    print("=" * 60)
    print("[1/4] 视频切片 ...")
    print("=" * 60)

    if args.mode == "raw":
        assert args.video_dir and args.npz_dir
        video_map = {}
        for f in Path(args.video_dir).rglob("*.mp4"):
            video_map[f.stem] = str(f)
        npz_map = {}
        for f in Path(args.npz_dir).rglob("*.npz"):
            npz_map[f.stem] = str(f)
    elif args.mode == "full_mp4":
        assert args.full_mp4_dir and args.npz_dir
        video_map, npz_map = scan_full_mp4(args.full_mp4_dir, args.npz_dir)

    # 配对
    paired = []
    for seg_id in video_map:
        if seg_id in npz_map:
            paired.append((
                video_map[seg_id], npz_map[seg_id], seg_id,
                clip_dir, args.clip_frames, args.stride,
                args.target_fps, resolution,
            ))
    print(f"配对: {len(paired)} 个视频 "
          f"(视频 {len(video_map)}, npz {len(npz_map)})")

    # 并行切片
    clips = []
    errors = []
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {ex.submit(_worker_cut, p): p[2] for p in paired}
        for future in tqdm(as_completed(futures), total=len(futures),
                           desc="切片"):
            seg_id, seg_clips, err = future.result()
            if err:
                errors.append(f"{seg_id}: {err}")
            clips.extend(seg_clips)

    if errors:
        print(f"  警告: {len(errors)} 个视频处理失败")
        for e in errors[:10]:
            print(f"    {e}")

    print(f"共生成 {len(clips)} 个 clip")

    if args.max_clips > 0:
        random.Random(args.seed).shuffle(clips)
        clips = clips[: args.max_clips]
        print(f"限制为 {args.max_clips} 个 clip")

    # --- 填充 prompt ---
    for clip in clips:
        sid = clip.get("segment_id", "")
        clip["prompt"] = prompt_map.get(sid, args.default_prompt)

    # ==========================================================
    # Phase 2: 计算 action
    # ==========================================================
    print("=" * 60)
    print("[2/4] 计算 action 标签 ...")
    print("=" * 60)

    compute_all_actions(
        clips,
        frame_interval=args.frame_interval,
        num_actions=args.num_actions,
        move_threshold=args.move_threshold,
        rot_threshold_deg=args.rot_threshold_deg,
    )

    # ==========================================================
    # Phase 3: 统计 + 采样权重
    # ==========================================================
    print("=" * 60)
    print("[3/4] 统计 action 分布 + 计算采样权重 ...")
    print("=" * 60)

    global_counter, action_freq = compute_action_stats(clips)

    print("\n全局 action 分布:")
    for idx, count in global_counter.most_common():
        pct = count / sum(global_counter.values()) * 100
        print(f"  [{idx:2d}] {IDX_TO_ACTION[idx]:10s}: {count:8d} ({pct:5.1f}%)")

    # 采样权重分布
    weights = [c["sample_weight"] for c in clips]
    print(f"\n采样权重: min={min(weights):.2f}  max={max(weights):.2f}  "
          f"mean={sum(weights)/len(weights):.2f}  median={sorted(weights)[len(weights)//2]:.2f}")

    # 保存统计
    stats = {
        "total_clips": len(clips),
        "total_segments": len(set(c.get("segment_id", "") for c in clips)),
        "clip_frames": args.clip_frames,
        "frame_interval": args.frame_interval,
        "num_actions": args.num_actions,
        "action_distribution": {
            IDX_TO_ACTION[k]: v
            for k, v in global_counter.most_common()
        },
        "action_frequency": {
            IDX_TO_ACTION[k]: round(v, 6)
            for k, v in action_freq.items()
        },
    }
    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n统计已保存: {stats_path}")

    # ==========================================================
    # Phase 4: 划分 stage + 保存 manifest
    # ==========================================================
    print("=" * 60)
    print("[4/4] 划分 stage + 保存 manifest ...")
    print("=" * 60)

    stage_clips = split_stages(clips, args.stage_ratios, seed=args.seed)

    for stage_name, stage_data in stage_clips.items():
        manifest_path = os.path.join(
            args.output_dir, f"manifest_{stage_name}.json"
        )
        save_manifest(stage_data, manifest_path, stage_name=stage_name)

        # Stage 内 action 分布
        stage_counter = Counter()
        for c in stage_data:
            stage_counter.update(c["actions"])
        top3 = stage_counter.most_common(3)
        top3_str = ", ".join(
            f"{IDX_TO_ACTION[k]}={v}" for k, v in top3
        )
        print(f"    top actions: {top3_str}")

    # 也保存一个完整的（不分 stage）
    full_path = os.path.join(args.output_dir, "manifest_all.json")
    save_manifest(clips, full_path, stage_name="all")

    print(f"\n完成! 输出目录: {args.output_dir}")
    print(f"  clips/          : {len(clips)} 个 mp4+npy")
    print(f"  manifest_all.json : 全部")
    for i, (name, data) in enumerate(stage_clips.items()):
        print(f"  manifest_{name}.json : {len(data)} clips "
              f"(ratio={args.stage_ratios[i]})")


if __name__ == "__main__":
    main()
