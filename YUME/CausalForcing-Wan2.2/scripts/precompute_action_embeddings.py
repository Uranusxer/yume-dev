#!/usr/bin/env python3
"""
Pre-compute T5 action embeddings for all actions in ACTION_VOCAB.
Run once before training. Output: a .pt file with {"vocab": [...], "embeddings": (N, 4096)}.

Usage:
    python scripts/precompute_action_embeddings.py \
        --checkpoint_path /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B \
        --output data/action_embeddings.pt
"""
import argparse
import os
import sys
import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.action_utils import precompute_action_embeddings, ACTION_VOCAB
from utils.wan2_2_wrapper import Wan22TextEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B",
        help="Path to Wan2.2 TI2V-5B checkpoint directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/action_embeddings.pt",
        help="Output .pt file path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device for T5 encoding",
    )
    args = parser.parse_args()

    print(f"Loading T5 text encoder from {args.checkpoint_path} ...")
    text_encoder = Wan22TextEncoder(checkpoint_path=args.checkpoint_path)
    text_encoder = text_encoder.to(args.device).eval()

    print(f"Computing embeddings for {len(ACTION_VOCAB)} actions ...")
    embeddings = precompute_action_embeddings(
        text_encoder=text_encoder,
        device=torch.device(args.device),
        save_path=args.output,
    )
    print(f"Done! Shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
