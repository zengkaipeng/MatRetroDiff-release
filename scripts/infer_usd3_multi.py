from __future__ import annotations

import argparse
import sys
from pathlib import Path

from matretrodiff.inference.multi import run_multi_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cached inference across multiple USD3 run folders.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=["retro", "ceder"],
        default=None,
        help=(
            "Optional dataset prefix passed to infer_usd3.py. When set, "
            "only run folders trained with the same saved dataset are used. "
            "Omit it to evaluate runs trained without a dataset prefix."
        ),
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        required=True,
        help="Directory containing one or more training run folders.",
    )
    parser.add_argument(
        "--mode",
        choices=["min_loss", "min_val"],
        required=True,
        help="Checkpoint selection policy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory for multi-run inference outputs.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset"),
        help="Dataset directory passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help=(
            "Explicit split CSV passed to infer_usd3.py. Use with "
            "--precursor-id-json when --dataset is omitted and data-dir has "
            "multiple dataset file pairs."
        ),
    )
    parser.add_argument(
        "--precursor-id-json",
        type=Path,
        default=None,
        help="Explicit precursor ID JSON passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--sample-times",
        type=int,
        default=100,
        help="Total repeated samples per target row.",
    )
    parser.add_argument(
        "--store-gap",
        type=int,
        default=100,
        help="Metric storage gap passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Compute Combo@1 through Combo@K.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device string passed to infer_usd3.py.",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help=(
            "Comma-separated device list for task-level parallel inference, "
            "for example 'cuda:0,cuda:1'. Each uncached run is scheduled on "
            "one listed device. Overrides --device for launched jobs."
        ),
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch infer_usd3.py.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help=(
            "Optional override for the training diffusion timestep count. "
            "Use 0 for continuous-time checkpoints. "
            "By default this is read per run from args.json or "
            "training_log.json."
        ),
    )
    parser.add_argument(
        "--num-backward-steps",
        type=int,
        default=-1,
        help=(
            "Reverse sampling steps. Use -1 to match --num-steps in "
            "discrete mode. Required as a positive integer when "
            "--num-steps=0."
        ),
    )
    parser.add_argument(
        "--allow-nonstrict-load",
        dest="allow_nonstrict_load",
        action="store_true",
        help=(
            "Pass --allow-nonstrict-load to infer_usd3.py for intentional "
            "architecture-compatible checkpoint migrations."
        ),
    )
    parser.add_argument(
        "--scilence",
        action="store_true",
        help="Pass --scilence to infer_usd3.py.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cache coverage and rerun inference.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without launching inference.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    infer_script_path = Path(__file__).with_name("infer_usd3.py")
    return run_multi_inference(args, infer_script_path)


if __name__ == "__main__":
    raise SystemExit(main())
