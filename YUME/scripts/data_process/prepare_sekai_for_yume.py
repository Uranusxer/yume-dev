#!/usr/bin/env python3
"""
Sekai数据集转YUME训练格式处理脚本

功能：
1. 解压Sekai数据集的zip文件（包含mp4视频和npz相机轨迹）
2. 使用相机轨迹计算键盘/鼠标控制信号
3. 按控制类型将视频组织到 Keys_X_Mouse_Y/ 目录结构
4. 生成YUME训练所需的元数据文件（.txt和.npy）

使用方法：
    python prepare_sekai_for_yume.py \
        --zip_path /path/to/sekai-game-walking.zip \
        --output_dir /path/to/mp4_frame \
        --num_workers 8

作者: Claude Code
日期: 2025-01-18
"""

import argparse
import os
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm


def decode_camera_controls_from_c2w_sequence(
    cam_c2w, stride=1, translation_threshold=0.0001, rotation_threshold=0.001
):
    """
    将相机c2w矩阵序列解码为键盘/鼠标控制信号

    Args:
        cam_c2w: (N, 4, 4) 相机外参矩阵序列
        stride: 帧采样步长
        translation_threshold: 平移阈值
        rotation_threshold: 旋转阈值

    Returns:
        控制序列列表，每个元素包含 frame, keys, mouse
    """
    c2w_matrices = cam_c2w[::stride]
    translation_threshold = translation_threshold * stride
    rotation_threshold = rotation_threshold * stride

    control_sequence = []

    for i in range(len(c2w_matrices) - 1):
        T_curr = c2w_matrices[i]
        T_next = c2w_matrices[i + 1]

        # 相对变换（以当前帧为原点）
        T_rel = np.linalg.inv(T_curr) @ T_next
        R_rel = T_rel[:3, :3]
        t_rel = T_rel[:3, 3]  # 平移（在当前相机坐标系中）

        # —— 键盘方向判定（WASD） ——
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

        # —— 鼠标方向（Yaw + Pitch） ——
        roc = Rotation.from_matrix(R_rel).as_euler("xyz", degrees=False)

        mouse_horizontal = None
        mouse_vertical = None

        if roc[1] > rotation_threshold:
            mouse_horizontal = "→"
        elif roc[1] < -rotation_threshold:
            mouse_horizontal = "←"

        if roc[0] > rotation_threshold:
            mouse_vertical = "↑"
        elif roc[0] < -rotation_threshold:
            mouse_vertical = "↓"

        # 组合方向
        if mouse_horizontal and mouse_vertical:
            mouse_dir = mouse_vertical + mouse_horizontal
        else:
            mouse_dir = mouse_horizontal or mouse_vertical or "·"

        control_sequence.append({"frame": i, "keys": key_command, "mouse": mouse_dir})

    return control_sequence


def get_dominant_control(control_sequence):
    """
    获取控制序列中最主要的控制类型

    Args:
        control_sequence: 控制序列列表

    Returns:
        (dominant_keys, dominant_mouse) 元组
    """
    if not control_sequence:
        return "None", "·"

    # 统计每种组合的出现次数
    combinations = [(c["keys"], c["mouse"]) for c in control_sequence]
    counter = Counter(combinations)

    # 返回最频繁的组合
    dominant = counter.most_common(1)[0][0]
    return dominant


def sanitize_dirname(keys, mouse):
    """
    生成安全的目录名（处理特殊字符）

    Args:
        keys: 键盘控制字符串
        mouse: 鼠标控制字符串

    Returns:
        安全的目录名
    """
    # 替换特殊字符为安全字符
    mouse_map = {
        "→": "Right",
        "←": "Left",
        "↑": "Up",
        "↓": "Down",
        "↑→": "UpRight",
        "↑←": "UpLeft",
        "↓→": "DownRight",
        "↓←": "DownLeft",
        "·": "Still",
    }

    keys_safe = keys.replace("+", "_")
    mouse_safe = mouse_map.get(mouse, mouse)

    return f"Keys_{keys_safe}_Mouse_{mouse_safe}"


def create_metadata_txt(output_path, start_frame, end_frame, keys, mouse):
    """
    创建YUME格式的元数据txt文件

    Args:
        output_path: 输出路径
        start_frame: 起始帧
        end_frame: 结束帧
        keys: 键盘控制
        mouse: 鼠标控制
    """
    duration = end_frame - start_frame + 1
    content = f"""Start Frame: {start_frame}
End Frame: {end_frame}
Duration: {duration} frames
Keys: {keys}
Mouse: {mouse}
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)


def convert_sekai_filename_to_yume(sekai_name):
    """
    将Sekai文件名格式转换为YUME兼容格式

    Sekai格式: 00700100003_0017250_0019050 (id_start_end)
    YUME格式:  00700100003_frames_0017250-0019050 (id_frames_start-end)

    Args:
        sekai_name: Sekai格式的文件名（不含扩展名）

    Returns:
        YUME兼容的文件名
    """
    parts = sekai_name.rsplit('_', 2)
    if len(parts) == 3:
        video_id, start, end = parts
        return f"{video_id}_frames_{start}-{end}"
    return sekai_name  # 如果格式不匹配，返回原名


def process_single_video(args):
    """
    处理单个视频文件

    Args:
        args: (mp4_path, npz_path, output_dir, video_name, full_mp4_dir) 元组

    Returns:
        (success, message) 元组
    """
    mp4_path, npz_path, output_dir, video_name, full_mp4_dir = args

    try:
        # 加载相机轨迹
        if not os.path.exists(npz_path):
            return False, f"NPZ not found: {npz_path}"

        data = np.load(npz_path)
        if "extrinsic" not in data:
            return False, f"No extrinsic in {npz_path}"

        extrinsic = data["extrinsic"]  # (N, 4, 4)

        # 计算控制序列
        control_sequence = decode_camera_controls_from_c2w_sequence(extrinsic)

        if not control_sequence:
            return False, f"Empty control sequence for {video_name}"

        # 获取主要控制类型
        dominant_keys, dominant_mouse = get_dominant_control(control_sequence)

        # 创建目录
        dir_name = sanitize_dirname(dominant_keys, dominant_mouse)
        target_dir = os.path.join(output_dir, dir_name)
        os.makedirs(target_dir, exist_ok=True)

        # 转换文件名为YUME兼容格式
        yume_name = convert_sekai_filename_to_yume(video_name)

        # 复制mp4
        target_mp4 = os.path.join(target_dir, f"{yume_name}.mp4")
        if os.path.exists(mp4_path):
            shutil.copy2(mp4_path, target_mp4)
        else:
            return False, f"MP4 not found: {mp4_path}"

        # 同时复制原视频到full_mp4目录（用于上下文帧）
        if full_mp4_dir:
            # 提取video_id (例如 00700100003)
            parts = video_name.rsplit('_', 2)
            if len(parts) == 3:
                video_id = parts[0]
                full_video_subdir = os.path.join(full_mp4_dir, video_id)
                os.makedirs(full_video_subdir, exist_ok=True)
                full_video_path = os.path.join(full_video_subdir, f"{video_name}.mp4")
                if not os.path.exists(full_video_path):
                    shutil.copy2(mp4_path, full_video_path)

        # 创建txt元数据
        target_txt = os.path.join(target_dir, f"{yume_name}.txt")
        num_frames = len(extrinsic)
        create_metadata_txt(target_txt, 0, num_frames - 1, dominant_keys, dominant_mouse)

        # 保存extrinsic为npy
        target_npy = os.path.join(target_dir, f"{yume_name}.npy")
        np.save(target_npy, extrinsic)

        return True, f"Processed: {video_name} -> {dir_name}/{yume_name}"

    except Exception as e:
        return False, f"Error processing {video_name}: {str(e)}"


def extract_and_process_zip(zip_path, output_dir, temp_dir, full_mp4_dir=None, num_workers=8):
    """
    解压并处理zip文件

    Args:
        zip_path: zip文件路径
        output_dir: 输出目录（mp4_frame格式）
        temp_dir: 临时解压目录
        full_mp4_dir: full_mp4目录（用于存放完整视频供上下文帧使用）
        num_workers: 并行处理的worker数量
    """
    print(f"[1/4] 解压 {zip_path}...")

    # 创建目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)
    if full_mp4_dir:
        os.makedirs(full_mp4_dir, exist_ok=True)

    # 解压
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(temp_dir)

    print(f"[2/4] 扫描解压后的文件...")

    # 收集所有mp4和npz文件
    mp4_files = {}
    npz_files = {}

    for root, dirs, files in os.walk(temp_dir):
        for f in files:
            full_path = os.path.join(root, f)
            name = os.path.splitext(f)[0]
            if f.endswith(".mp4"):
                mp4_files[name] = full_path
            elif f.endswith(".npz"):
                npz_files[name] = full_path

    # 找到配对的文件
    paired = []
    for name in mp4_files:
        if name in npz_files:
            paired.append((mp4_files[name], npz_files[name], output_dir, name, full_mp4_dir))

    print(f"[3/4] 找到 {len(paired)} 对视频-轨迹文件，开始处理...")

    # 并行处理
    success_count = 0
    fail_count = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_video, args): args for args in paired}

        with tqdm(total=len(paired), desc="处理视频") as pbar:
            for future in as_completed(futures):
                success, msg = future.result()
                if success:
                    success_count += 1
                else:
                    fail_count += 1
                    if fail_count <= 10:  # 只打印前10个错误
                        tqdm.write(f"  [WARN] {msg}")
                pbar.update(1)

    print(f"[4/4] 处理完成: 成功 {success_count}, 失败 {fail_count}")

    # 统计输出目录结构
    print("\n输出目录结构:")
    for d in sorted(os.listdir(output_dir)):
        dir_path = os.path.join(output_dir, d)
        if os.path.isdir(dir_path):
            count = len([f for f in os.listdir(dir_path) if f.endswith(".mp4")])
            print(f"  {d}: {count} 个视频")


def merge_split_zip(part_aa, part_ab, output_zip):
    """
    合并分片的zip文件

    Args:
        part_aa: 第一个分片路径
        part_ab: 第二个分片路径
        output_zip: 输出的完整zip路径
    """
    print(f"合并 {part_aa} 和 {part_ab}...")
    with open(output_zip, 'wb') as outfile:
        for part in [part_aa, part_ab]:
            with open(part, 'rb') as infile:
                shutil.copyfileobj(infile, outfile)
    print(f"合并完成: {output_zip}")


def main():
    parser = argparse.ArgumentParser(
        description="将Sekai数据集转换为YUME训练格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理单个zip文件
  python prepare_sekai_for_yume.py \\
      --zip_path /path/to/sekai-game-drone.zip \\
      --output_dir ./mp4_frame \\
      --num_workers 8

  # 处理分片的zip文件（自动合并）
  python prepare_sekai_for_yume.py \\
      --zip_part_aa /path/to/sekai-game-walking.zip.part_aa \\
      --zip_part_ab /path/to/sekai-game-walking.zip.part_ab \\
      --output_dir ./mp4_frame
        """
    )

    parser.add_argument("--zip_path", type=str, help="Sekai数据集zip文件路径")
    parser.add_argument("--zip_part_aa", type=str, help="分片zip的part_aa路径")
    parser.add_argument("--zip_part_ab", type=str, help="分片zip的part_ab路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录（mp4_frame格式）")
    parser.add_argument("--full_mp4_dir", type=str, help="full_mp4目录（用于存放完整视频供上下文帧使用）")
    parser.add_argument("--temp_dir", type=str, default="/tmp/sekai_extract", help="临时解压目录")
    parser.add_argument("--num_workers", type=int, default=8, help="并行处理的worker数量")
    parser.add_argument("--keep_temp", action="store_true", help="处理完成后保留临时文件")

    args = parser.parse_args()

    # 确定要处理的zip文件
    zip_to_process = args.zip_path

    if args.zip_part_aa and args.zip_part_ab:
        # 合并分片
        merged_zip = os.path.join(args.temp_dir, "merged.zip")
        os.makedirs(args.temp_dir, exist_ok=True)
        merge_split_zip(args.zip_part_aa, args.zip_part_ab, merged_zip)
        zip_to_process = merged_zip

    if not zip_to_process:
        parser.error("请指定 --zip_path 或 --zip_part_aa/--zip_part_ab")

    if not os.path.exists(zip_to_process):
        parser.error(f"文件不存在: {zip_to_process}")

    # 处理
    extract_and_process_zip(
        zip_path=zip_to_process,
        output_dir=args.output_dir,
        temp_dir=args.temp_dir,
        full_mp4_dir=args.full_mp4_dir,
        num_workers=args.num_workers
    )

    # 清理临时文件
    if not args.keep_temp and os.path.exists(args.temp_dir):
        print(f"\n清理临时目录: {args.temp_dir}")
        shutil.rmtree(args.temp_dir)

    print("\n完成!")
    print(f"输出目录: {args.output_dir}")
    print("可以使用以下命令验证数据集:")
    print(f'  python -c "from fastvideo.dataset.t2v_datasets import StableVideoAnimationDataset; ds = StableVideoAnimationDataset(1, 33, 960, 544, root_dir=\'{args.output_dir}\'); print(f\'Dataset size: {{len(ds)}}\')"')


if __name__ == "__main__":
    main()
