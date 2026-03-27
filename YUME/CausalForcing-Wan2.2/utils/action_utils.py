"""
Action vocabulary, T5 pre-computation, and per-frame cross-attention utilities
for Stage 0 SFT with per-latent-frame action conditioning.
"""
import os
import json
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Action vocabulary
# ---------------------------------------------------------------------------
# Movement keys
_MOVE = ["W", "A", "S", "D", "WA", "WD", "SA", "SD", "IDLE"]
# Mouse / camera rotation
_MOUSE = ["ML", "MR", "MU", "MD", "IDLE"]

# Full combinatorial vocab: "W", "W+ML", "A+MR", "IDLE", ...
ACTION_VOCAB: List[str] = []
for m in _MOVE:
    for r in _MOUSE:
        if m == "IDLE" and r == "IDLE":
            ACTION_VOCAB.append("IDLE")
        elif r == "IDLE":
            ACTION_VOCAB.append(m)
        elif m == "IDLE":
            ACTION_VOCAB.append(r)
        else:
            ACTION_VOCAB.append(f"{m}+{r}")

# De-duplicate while preserving order
_seen = set()
_unique = []
for a in ACTION_VOCAB:
    if a not in _seen:
        _seen.add(a)
        _unique.append(a)
ACTION_VOCAB = _unique

ACTION_TO_IDX: Dict[str, int] = {a: i for i, a in enumerate(ACTION_VOCAB)}
IDX_TO_ACTION: Dict[int, str] = {i: a for a, i in ACTION_TO_IDX.items()}

# Natural-language descriptions for T5 encoding
ACTION_DESCRIPTIONS: Dict[str, str] = {
    "W": "camera moves forward",
    "A": "camera moves left",
    "S": "camera moves backward",
    "D": "camera moves right",
    "WA": "camera moves forward and left",
    "WD": "camera moves forward and right",
    "SA": "camera moves backward and left",
    "SD": "camera moves backward and right",
    "IDLE": "camera stays still",
    "ML": "camera turns left",
    "MR": "camera turns right",
    "MU": "camera looks up",
    "MD": "camera looks down",
}

# Combination descriptions
for m in _MOVE:
    for r in _MOUSE:
        key = f"{m}+{r}" if m != "IDLE" and r != "IDLE" else None
        if key and key not in ACTION_DESCRIPTIONS:
            m_desc = ACTION_DESCRIPTIONS.get(m, "")
            r_desc = ACTION_DESCRIPTIONS.get(r, "")
            if m_desc and r_desc:
                ACTION_DESCRIPTIONS[key] = f"{m_desc}, {r_desc.replace('camera ', '')}"


def get_action_description(action: str) -> str:
    return ACTION_DESCRIPTIONS.get(action, f"camera performs {action}")


# ---------------------------------------------------------------------------
# T5 pre-computation
# ---------------------------------------------------------------------------
@torch.no_grad()
def precompute_action_embeddings(
    text_encoder: nn.Module,
    device: torch.device,
    save_path: Optional[str] = None,
) -> torch.Tensor:
    """Encode every action description via T5 and mean-pool to a single vector.

    Returns:
        embeddings: Tensor of shape (num_actions, 4096)
    """
    descriptions = [get_action_description(a) for a in ACTION_VOCAB]
    all_embeddings = []
    for desc in descriptions:
        out = text_encoder([desc])  # {"prompt_embeds": [1, 512, 4096]}
        emb = out["prompt_embeds"][0]  # [512, 4096]
        # Mean pool over non-zero tokens
        mask = (emb.abs().sum(-1) > 0).float()  # [512]
        if mask.sum() > 0:
            pooled = (emb * mask.unsqueeze(-1)).sum(0) / mask.sum()
        else:
            pooled = emb.mean(0)
        all_embeddings.append(pooled)

    embeddings = torch.stack(all_embeddings, dim=0)  # (N, 4096)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"vocab": ACTION_VOCAB, "embeddings": embeddings.cpu()}, save_path)
        print(f"Saved {len(ACTION_VOCAB)} action embeddings to {save_path}")
    return embeddings


def load_action_embeddings(path: str, device: torch.device = None) -> torch.Tensor:
    """Load pre-computed action embeddings. Returns (num_actions, 4096)."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    emb = data["embeddings"]
    if device:
        emb = emb.to(device)
    return emb


# ---------------------------------------------------------------------------
# Per-frame cross-attention helper
# ---------------------------------------------------------------------------
def build_per_frame_context(
    text_context: torch.Tensor,
    text_context_lens: Optional[torch.Tensor],
    action_emb: torch.Tensor,
    text_embedding_layer: nn.Module,
    num_frames: int,
    tokens_per_frame: int,
) -> tuple:
    """Build per-frame context for cross-attention.

    This function prepares context so that each latent frame's spatial tokens
    attend to [global_prompt | action_i] where action_i is that frame's action.

    Args:
        text_context: (B, L_text, dim) — already projected text embeddings
        text_context_lens: (B,) or None — actual text lengths per sample
        action_emb: (B, F, dim) — per-frame action embeddings (already projected)
        text_embedding_layer: nn.Module — the text_embedding projection layer
        num_frames: int — number of latent frames
        tokens_per_frame: int — spatial tokens per frame

    Returns:
        context_expanded: (B*F, L_text+1, dim) — per-frame context
        context_lens_expanded: (B*F,) or None — per-frame context lengths
    """
    B, L_text, dim = text_context.shape

    # Repeat text for each frame: (B, L, dim) -> (B*F, L, dim)
    text_expanded = text_context.unsqueeze(1).expand(B, num_frames, L_text, dim)
    text_expanded = text_expanded.reshape(B * num_frames, L_text, dim)

    # Action: (B, F, dim) -> (B*F, 1, dim)
    action_flat = action_emb.reshape(B * num_frames, 1, dim)

    # Concatenate: (B*F, L_text+1, dim)
    context_expanded = torch.cat([text_expanded, action_flat], dim=1)

    # Context lens
    if text_context_lens is not None:
        # Each frame sees original text length + 1 action token
        lens_expanded = text_context_lens.unsqueeze(1).expand(B, num_frames)
        lens_expanded = lens_expanded.reshape(B * num_frames) + 1
    else:
        lens_expanded = None

    return context_expanded, lens_expanded


# ---------------------------------------------------------------------------
# Camera trajectory → action mapping
# ---------------------------------------------------------------------------
def extrinsic_to_action(
    ext_start: np.ndarray,
    ext_end: np.ndarray,
    move_threshold: float = 0.01,
    rot_threshold_deg: float = 1.0,
) -> str:
    """Convert two 4x4 extrinsic matrices into an action token.

    The extrinsic matrix is world-to-camera (or camera-to-world depending on
    convention). We compute the delta in the camera's local coordinate frame.

    Args:
        ext_start: (4, 4) extrinsic matrix at start
        ext_end: (4, 4) extrinsic matrix at end
        move_threshold: minimum translation magnitude to count as movement
        rot_threshold_deg: minimum rotation angle (degrees) to count as rotation

    Returns:
        action string, e.g. "W", "WA+ML", "IDLE"
    """
    R_start = ext_start[:3, :3]
    t_start = ext_start[:3, 3]
    t_end = ext_end[:3, 3]

    # Translation in camera-local coordinates
    delta_world = t_end - t_start
    delta_local = R_start.T @ delta_world  # (3,) in camera frame

    # Forward is typically -z or +z depending on convention; we use +z
    forward = delta_local[2]
    right = delta_local[0]

    # Classify movement
    move_parts = []
    if abs(forward) > move_threshold:
        move_parts.append("W" if forward > 0 else "S")
    if abs(right) > move_threshold:
        move_parts.append("D" if right > 0 else "A")
    move = "".join(move_parts) if move_parts else "IDLE"

    # Rotation: compute relative rotation
    R_end = ext_end[:3, :3]
    R_delta = R_start.T @ R_end  # relative rotation

    # Extract yaw (left/right) and pitch (up/down) from rotation matrix
    # R_delta rotates from start frame to end frame
    yaw = np.arctan2(R_delta[0, 2], R_delta[2, 2])  # rotation around Y axis
    pitch = np.arcsin(np.clip(-R_delta[1, 2], -1, 1))  # rotation around X axis

    yaw_deg = np.degrees(yaw)
    pitch_deg = np.degrees(pitch)

    rot_parts = []
    if abs(yaw_deg) > rot_threshold_deg:
        rot_parts.append("MR" if yaw_deg > 0 else "ML")
    if abs(pitch_deg) > rot_threshold_deg:
        rot_parts.append("MD" if pitch_deg > 0 else "MU")
    rotation = rot_parts[0] if len(rot_parts) == 1 else "IDLE"
    if len(rot_parts) > 1:
        rotation = rot_parts[0]  # Take dominant rotation

    # Combine
    if move == "IDLE" and rotation == "IDLE":
        return "IDLE"
    elif rotation == "IDLE":
        return move
    elif move == "IDLE":
        return rotation
    else:
        return f"{move}+{rotation}"


def compute_actions_for_clip(
    extrinsics: np.ndarray,
    frame_interval: int = 4,
    num_actions: int = 30,
    move_threshold: float = 0.01,
    rot_threshold_deg: float = 1.0,
) -> List[str]:
    """Compute action tokens for each latent frame interval in a video clip.

    Args:
        extrinsics: (N, 4, 4) array of camera extrinsic matrices
        frame_interval: number of video frames per action (default 4 = 1 latent frame)
        num_actions: number of actions to output
        move_threshold: see extrinsic_to_action
        rot_threshold_deg: see extrinsic_to_action

    Returns:
        List of action strings, length = num_actions
    """
    actions = []
    for i in range(num_actions):
        start_idx = i * frame_interval
        end_idx = min(start_idx + frame_interval, len(extrinsics) - 1)
        if start_idx >= len(extrinsics) or end_idx >= len(extrinsics):
            actions.append("IDLE")
            continue
        action = extrinsic_to_action(
            extrinsics[start_idx], extrinsics[end_idx],
            move_threshold=move_threshold, rot_threshold_deg=rot_threshold_deg,
        )
        # Validate against vocab
        if action not in ACTION_TO_IDX:
            action = "IDLE"
        actions.append(action)
    return actions
