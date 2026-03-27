#!/usr/bin/env python3
"""
Sekai real-walking-hq 数据集预处理脚本

将 1800帧(60s) 的视频切成 33帧 片段，计算控制信号，
输出格式与 prepare_sekai_for_yume.py 兼容。

输入：
  - 12 个 tar 文件（mp4 视频，564GB）
  - 1 个 zip 文件（npz 相机轨迹，1.9GB）

输出：
  mp4_frame/                     ← 训练用 root_dir
    Keys_W_Mouse_Still/
      {seg_id}_frames_{start}-{end}.mp4
      {seg_id}_frames_{start}-{end}.txt
      {seg_id}_frames_{start}-{end}.npy
    ...
  sekai/                         ← 训练用 full_mp4（pack frame）
    {seg_id}/
      {seg_id}.mp4               ← 完整 1800帧视频

用法：
    python prepare_real_walking_hq.py \
        --tar_dir /cephfs/shared/data/sekai-real-walking-hq \
        --npz_zip /cephfs/shared/data/datasets--Lixsp11--Sekai-Project/sekai-real-walking-hq.zip \
        --output_dir ./mp4_frame \
        --full_mp4_dir ./sekai \
        --clip_frames 33 \
        --stride 33 \
        --num_workers 16
"""

import argparse
import io
import os
import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm


# ============================================================
# 控制信号计算（复用 prepare_sekai_for_yume.py 的逻辑）
# ============================================================

def decode_camera_controls(cam_c2w, stride=1,
                           translation_threshold=0.0001,
                           rotation_threshold=0.001):
    """将 c2w 矩阵序列解码为 Keys/Mouse 控制信号"""
    c2w_matrices = cam_c2w[::stride]
    translation_threshold = translation_threshold * stride
    rotation_threshold = rotation_threshold * stride

    control_sequence = []
    for i in range(len(c2w_matrices) - 1):
        T_rel = np.linalg.inv(c2w_matrices[i]) @ c2w_matrices[i + 1]
        t_rel = T_rel[:3, 3]

        # WASD
        keys = []
        x_move, _, z_move = t_rel
        if z_move > translation_threshold:
            keys.append("W")
        if z_move < -translation_threshold:
            keys.append("S")
        if x_move > translation_threshold:
            keys.append("D")
        if x_move < -translation_threshold:
            keys.append("A")
        key_command = "+".join(keys) if keys else "None"

        # Mouse
        roc = Rotation.from_matrix(T_rel[:3, :3]).as_euler("xyz", degrees=False)
        mouse_h = None
        mouse_v = None
        if roc[1] > rotation_threshold:
            mouse_h = "→"
        elif roc[1] < -rotation_threshold:
            mouse_h = "←"
        if roc[0] > rotation_threshold:
            mouse_v = "↑"
        elif roc[0] < -rotation_threshold:
            mouse_v = "↓"

        if mouse_h and mouse_v:
            mouse_dir = mouse_v + mouse_h
        else:
            mouse_dir = mouse_h or mouse_v or "·"

        control_sequence.append({"keys": key_command, "mouse": mouse_dir})

    return control_sequence


def get_dominant_control(control_sequence):
    """取序列中出现最多的 Keys/Mouse 组合"""
    if not control_sequence:
        return "None", "·"
    combinations = [(c["keys"], c["mouse"]) for c in control_sequence]
    return Counter(combinations).most_common(1)[0][0]


def sanitize_dirname(keys, mouse):
    """生成安全目录名"""
    mouse_map = {
        "→": "Right", "←": "Left", "↑": "Up", "↓": "Down",
        "↑→": "UpRight", "↑←": "UpLeft",
        "↓→": "DownRight", "↓←": "DownLeft",
        "·": "Still",
    }
    keys_safe = keys.replace("+", "_")
    mouse_safe = mouse_map.get(mouse, mouse)
    return f"Keys_{keys_safe}_Mouse_{mouse_safe}"


# ============================================================
# 视频切片
# ============================================================

def cut_video_to_clips(video_path, extrinsic, segment_id,
                       output_dir, full_mp4_dir,
                       clip_frames=33, stride=33):
    """
    将一个 1800帧视频切成多个 clip_frames 帧的片段

    Args:
        video_path: 源视频路径
        extrinsic: (N, 4, 4) 相机外参
        segment_id: 视频标识符 e.g. "P6UO6gP5l10_0290284_0292084"
        output_dir: mp4_frame 输出目录
        full_mp4_dir: sekai 目录（放完整视频供 pack frame）
        clip_frames: 每段帧数 (默认 33)
        stride: 切片步长 (默认 33, 即不重叠)

    Returns:
        (成功片段数, 失败信息列表)
    """
    from decord import VideoReader, cpu

    try:
        vr = VideoReader(video_path, ctx=cpu(0))
    except Exception as e:
        return 0, [f"Cannot read video {video_path}: {e}"]

    total_frames = len(vr)
    num_extrinsic = extrinsic.shape[0]

    # 取帧数和相机数据的较小值
    usable_frames = min(total_frames, num_extrinsic)

    if usable_frames < clip_frames:
        return 0, [f"Too few frames ({usable_frames}) in {segment_id}"]

    # 复制完整视频到 full_mp4_dir/{segment_id}/{segment_id}.mp4
    if full_mp4_dir:
        full_dir = os.path.join(full_mp4_dir, segment_id)
        os.makedirs(full_dir, exist_ok=True)
        full_dst = os.path.join(full_dir, f"{segment_id}.mp4")
        if not os.path.exists(full_dst):
            shutil.copy2(video_path, full_dst)

    success_count = 0
    errors = []

    # 读取视频帧的尺寸
    sample_frame = vr[0].asnumpy()
    h, w = sample_frame.shape[:2]

    for clip_start in range(0, usable_frames - clip_frames + 1, stride):
        clip_end = clip_start + clip_frames  # exclusive

        # 该片段的 extrinsic
        clip_ext = extrinsic[clip_start:clip_end]

        # 计算控制信号
        ctrl_seq = decode_camera_controls(clip_ext)
        dominant_keys, dominant_mouse = get_dominant_control(ctrl_seq)

        # 目录
        dir_name = sanitize_dirname(dominant_keys, dominant_mouse)
        target_dir = os.path.join(output_dir, dir_name)
        os.makedirs(target_dir, exist_ok=True)

        # YUME 命名: {segment_id}_frames_{clip_start}-{clip_end}
        # clip_end 用 exclusive 值（与 game-walking 一致: end_frame 实际是 exclusive）
        start_str = f"{clip_start:07d}"
        end_str = f"{clip_end:07d}"
        yume_name = f"{segment_id}_frames_{start_str}-{end_str}"

        mp4_path = os.path.join(target_dir, f"{yume_name}.mp4")
        txt_path = os.path.join(target_dir, f"{yume_name}.txt")
        npy_path = os.path.join(target_dir, f"{yume_name}.npy")

        # 跳过已存在的
        if os.path.exists(mp4_path):
            success_count += 1
            continue

        try:
            # 读帧并写 mp4
            frames = vr.get_batch(list(range(clip_start, clip_end))).asnumpy()
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(mp4_path, fourcc, 30, (w, h))
            for frame in frames:
                out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            out.release()

            # 写 txt 元数据
            # Start Frame = clip 在完整 1800帧视频中的起始位置
            # 训练时 pack frame 用这个值从 full_mp4 中读取前置帧
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"Start Frame: {clip_start}\n")
                f.write(f"End Frame: {clip_end - 1}\n")
                f.write(f"Duration: {clip_frames} frames\n")
                f.write(f"Keys: {dominant_keys}\n")
                f.write(f"Mouse: {dominant_mouse}\n")

            # 写 npy (该片段的 extrinsic)
            np.save(npy_path, clip_ext)

            success_count += 1

        except Exception as e:
            errors.append(f"Error writing clip {yume_name}: {e}")
            # 清理不完整文件
            for p in [mp4_path, txt_path, npy_path]:
                if os.path.exists(p):
                    os.remove(p)

    return success_count, errors


def process_single_video(args):
    """处理单个视频（供多进程调用）"""
    video_path, npz_path, segment_id, output_dir, full_mp4_dir, clip_frames, stride = args
    try:
        data = np.load(npz_path)
        extrinsic = data['extrinsic']
        count, errors = cut_video_to_clips(
            video_path, extrinsic, segment_id,
            output_dir, full_mp4_dir,
            clip_frames, stride
        )
        return segment_id, count, errors
    except Exception as e:
        return segment_id, 0, [str(e)]


# ============================================================
# 主流程
# ============================================================

def extract_tars(tar_dir, temp_dir, skip_extract=False, extra_scan_dirs=None):
    """解压所有 tar 文件到临时目录"""
    os.makedirs(temp_dir, exist_ok=True)

    if not skip_extract:
        tar_files = sorted(Path(tar_dir).glob("*.tar"))
        print(f"找到 {len(tar_files)} 个 tar 文件")
        for tar_path in tqdm(tar_files, desc="解压 tar"):
            with tarfile.open(tar_path, 'r') as tf:
                tf.extractall(temp_dir)
    else:
        print(f"跳过 tar 解压，直接扫描已有目录")

    # 收集所有 mp4（扫描 temp_dir + 额外目录）
    mp4_map = {}
    scan_dirs = [temp_dir] + (extra_scan_dirs or [])
    for scan_dir in scan_dirs:
        if not os.path.exists(scan_dir):
            continue
        for root, dirs, files in os.walk(scan_dir):
            for f in files:
                if f.endswith('.mp4'):
                    name = os.path.splitext(f)[0]
                    if name not in mp4_map:
                        mp4_map[name] = os.path.join(root, f)

    print(f"共找到 {len(mp4_map)} 个 mp4")
    return mp4_map


def main():
    parser = argparse.ArgumentParser(
        description="将 Sekai real-walking-hq 数据集预处理为 YUME 训练格式"
    )
    parser.add_argument("--tar_dir", type=str, required=True,
                        help="包含 tar 文件的目录 (e.g. /cephfs/shared/data/sekai-real-walking-hq)")
    parser.add_argument("--npz_zip", type=str, required=True,
                        help="npz zip 文件路径")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="输出 mp4_frame 目录")
    parser.add_argument("--full_mp4_dir", type=str, default=None,
                        help="输出 sekai 目录（存放完整视频供 pack frame 使用）")
    parser.add_argument("--temp_dir", type=str, default="/cephfs/shared/data/sekai-real-walking-hq-extracted",
                        help="解压目录（持久化存储）")
    parser.add_argument("--clip_frames", type=int, default=33,
                        help="每个 clip 的帧数 (默认 33)")
    parser.add_argument("--stride", type=int, default=33,
                        help="切片步长 (默认 33, 不重叠)")
    parser.add_argument("--num_workers", type=int, default=16,
                        help="并行处理的 worker 数量")
    parser.add_argument("--skip_extract", action="store_true",
                        help="跳过 tar/zip 解压（已解压过时使用）")
    parser.add_argument("--keep_temp", action="store_true",
                        help="保留解压文件")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: 解压 tar
    print("=" * 60)
    print("[1/4] 解压 tar 文件...")
    print("=" * 60)
    mp4_map = extract_tars(args.tar_dir, args.temp_dir,
                           skip_extract=args.skip_extract,
                           extra_scan_dirs=["/cephfs/shared/data/sekai-real-walking-hq-extracted"])

    # Step 2: 解压 npz zip 到磁盘
    print("=" * 60)
    print("[2/4] 解压 npz zip...")
    print("=" * 60)
    npz_temp_dir = os.path.join(args.temp_dir, "npz_extracted")
    os.makedirs(npz_temp_dir, exist_ok=True)
    if not args.skip_extract:
        with zipfile.ZipFile(args.npz_zip, 'r') as zf:
            zf.extractall(npz_temp_dir)
    else:
        print(f"跳过 npz 解压，直接扫描 {npz_temp_dir}")

    # 收集解压后的 npz 文件
    npz_map = {}
    for root, dirs, files in os.walk(npz_temp_dir):
        for f in files:
            if f.endswith('.npz'):
                stem = os.path.splitext(f)[0]
                npz_map[stem] = os.path.join(root, f)
    print(f"找到 {len(npz_map)} 个 npz 文件")

    # Step 3: 配对 mp4 和 npz
    print("=" * 60)
    print("[3/4] 配对并处理视频...")
    print("=" * 60)
    paired = []
    missing_npz = 0
    missing_mp4 = 0
    for seg_id, mp4_path in mp4_map.items():
        if seg_id in npz_map:
            paired.append((
                mp4_path, npz_map[seg_id], seg_id,
                args.output_dir, args.full_mp4_dir,
                args.clip_frames, args.stride
            ))
        else:
            missing_npz += 1

    for seg_id in npz_map:
        if seg_id not in mp4_map:
            missing_mp4 += 1

    print(f"配对成功: {len(paired)}")
    if missing_npz:
        print(f"  缺少 npz: {missing_npz}")
    if missing_mp4:
        print(f"  缺少 mp4: {missing_mp4}")

    # Step 4: 并行处理
    print("=" * 60)
    print("[4/4] 切片处理中...")
    print("=" * 60)
    total_clips = 0
    total_errors = 0

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(process_single_video, p): p[2] for p in paired}

        with tqdm(total=len(paired), desc="处理视频") as pbar:
            for future in as_completed(futures):
                seg_id, count, errors = future.result()
                total_clips += count
                if errors:
                    total_errors += len(errors)
                    for e in errors[:3]:  # 每个视频最多打印3条错误
                        tqdm.write(f"  [WARN] {seg_id}: {e}")
                pbar.update(1)

    # 清理
    if not args.keep_temp and os.path.exists(args.temp_dir):
        print(f"\n清理临时目录: {args.temp_dir}")
        shutil.rmtree(args.temp_dir)

    # 统计
    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"  视频数: {len(paired)}")
    print(f"  总 clip 数: {total_clips}")
    print(f"  错误数: {total_errors}")
    print(f"  输出目录: {args.output_dir}")
    if args.full_mp4_dir:
        print(f"  Full mp4 目录: {args.full_mp4_dir}")

    print("\n输出目录结构:")
    for d in sorted(os.listdir(args.output_dir)):
        dir_path = os.path.join(args.output_dir, d)
        if os.path.isdir(dir_path):
            count = len([f for f in os.listdir(dir_path) if f.endswith(".mp4")])
            print(f"  {d}: {count} 个 clip")


if __name__ == "__main__":
    main()
