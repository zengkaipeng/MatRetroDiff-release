from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from matretrodiff.training.checkpoint import load_full_training_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract an inference-weight checkpoint from a full last.pt "
            "training checkpoint."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Full last.pt checkpoint saved by scripts/train_usd3.py.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Path for the extracted lightweight checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used for checkpoint loading.",
    )
    return parser.parse_args()


def load_last_checkpoint(path: Path, device: str) -> dict[str, Any]:
    return load_full_training_checkpoint(path, torch.device(device))


def extract_weight_payload(
    checkpoint: dict[str, Any],
) -> dict[str, dict[str, torch.Tensor]]:
    state_key = "ema_model" if "ema_model" in checkpoint else "model"
    state = checkpoint[state_key]
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {state_key!r} is not a state dict.")
    return {"model": state}


def main() -> int:
    args = parse_args()
    checkpoint = load_last_checkpoint(args.checkpoint, args.device)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(extract_weight_payload(checkpoint), args.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
