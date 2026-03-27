"""
Dataset for Stage 0 SFT training with per-frame action conditioning.

Reads mp4 video clips directly (VAE encoding is done on-the-fly in the trainer).
Supports weighted sampling to balance action distribution.

Manifest format (JSON list):
[
  {
    "mp4_path": "/abs/path/to/clip.mp4",
    "prompt": "a forest scene with sunlight",
    "actions": [44, 4, 4, 0, 0, ...],   // 31 ints, indices into ACTION_VOCAB
    "sample_weight": 1.23               // optional, for balanced sampling
  },
  ...
]
"""
import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


class SFTDataset(Dataset):
    """SFT dataset that loads mp4 clips and returns raw pixel tensors.

    The trainer is responsible for VAE encoding.
    """

    def __init__(
        self,
        manifest_path: str,
        num_video_frames: int = 121,
        num_action_frames: int = 31,
        resolution: tuple = None,
    ):
        """
        Args:
            manifest_path: path to manifest JSON file.
            num_video_frames: number of video frames to read per clip (121).
            num_action_frames: number of action labels (31 = latent frames).
            resolution: (H, W) to resize frames, or None to keep original.
        """
        with open(manifest_path, encoding="utf-8") as f:
            self.items = json.load(f)

        self.num_video_frames = num_video_frames
        self.num_action_frames = num_action_frames
        self.resolution = resolution

        # Extract sample weights for WeightedRandomSampler
        self.weights = [
            item.get("sample_weight", 1.0) for item in self.items
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        # --- Read video frames ---
        frames = self._read_video(item["mp4_path"])  # (F, C, H, W) float32 [-1, 1]

        # --- Action indices ---
        actions = item["actions"][: self.num_action_frames]
        actions = torch.tensor(actions, dtype=torch.long)
        # Pad if too short
        if actions.shape[0] < self.num_action_frames:
            pad_val = actions[-1] if len(actions) > 0 else 0
            pad = actions.new_full(
                (self.num_action_frames - actions.shape[0],), pad_val
            )
            actions = torch.cat([actions, pad])

        return {
            "prompts": item.get("prompt", ""),
            "frames": frames,
            "action_indices": actions,
        }

    def _read_video(self, mp4_path):
        """Read video frames as (F, C, H, W) float32 tensor in [-1, 1]."""
        try:
            from decord import VideoReader, cpu as decord_cpu
            vr = VideoReader(mp4_path, ctx=decord_cpu(0))
            total = len(vr)
            n = min(self.num_video_frames, total)
            frames = vr.get_batch(list(range(n))).asnumpy()  # (F, H, W, C)
        except ImportError:
            cap = cv2.VideoCapture(mp4_path)
            frames_list = []
            for _ in range(self.num_video_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                frames_list.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            frames = np.stack(frames_list) if frames_list else np.zeros(
                (1, 480, 640, 3), dtype=np.uint8
            )

        # Resize if needed
        if self.resolution is not None:
            h_t, w_t = self.resolution
            if frames.shape[1] != h_t or frames.shape[2] != w_t:
                resized = np.empty(
                    (frames.shape[0], h_t, w_t, 3), dtype=np.uint8
                )
                for i in range(frames.shape[0]):
                    resized[i] = cv2.resize(
                        frames[i], (w_t, h_t),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                frames = resized

        # Pad if fewer frames than expected
        if frames.shape[0] < self.num_video_frames:
            pad = np.repeat(
                frames[-1:],
                self.num_video_frames - frames.shape[0],
                axis=0,
            )
            frames = np.concatenate([frames, pad], axis=0)
        frames = frames[: self.num_video_frames]

        # (F, H, W, C) uint8 -> (F, C, H, W) float32 [-1, 1]
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        tensor = tensor / 127.5 - 1.0
        return tensor

    def get_sampler(self):
        """Return a WeightedRandomSampler for balanced action training."""
        return WeightedRandomSampler(
            weights=self.weights,
            num_samples=len(self.weights),
            replacement=True,
        )
