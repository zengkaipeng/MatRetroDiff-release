from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from matretrodiff.evaluation.records import load_sample_rows
from matretrodiff.evaluation.repeated_sampling import (
    default_metrics_path,
    metrics_from_sample_rows,
    resolve_sample_times_from_rows,
    resolve_store_points,
    resolve_top_k,
    validate_sample_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recalculate inference metrics from sampled JSONL rows using "
            "drop-invalid post-processing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--samples-path",
        "--input-path",
        dest="samples_path",
        type=Path,
        required=True,
        help="JSONL file produced by scripts/infer_usd3.py.",
    )
    parser.add_argument(
        "--metrics-path",
        "--output-path",
        dest="metrics_path",
        type=Path,
        default=None,
        help="Output metrics JSON. Defaults to '<samples-path>.metrics.json'.",
    )
    parser.add_argument(
        "--sample-times",
        type=int,
        default=None,
        help=(
            "Repeated samples to score per target row. Defaults to all "
            "samples available in the JSONL."
        ),
    )
    parser.add_argument(
        "--store-gap",
        type=int,
        default=100,
        help=(
            "Store aggregate metrics every this many samples. Must be at "
            "least 100 and a multiple of 100. The final sample-times point "
            "is always stored even when not divisible by store-gap."
        ),
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Compute Combo@1 through Combo@K.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help=(
            "Optional training diffusion timestep count stored in the output "
            "metadata. If omitted, an existing metrics file is used when "
            "available."
        ),
    )
    parser.add_argument(
        "--num-backward-steps",
        type=int,
        default=None,
        help=(
            "Optional reverse sampling step count stored in the output "
            "metadata. If omitted, an existing metrics file is used when "
            "available."
        ),
    )
    parser.add_argument(
        "--time-mode",
        choices=["discrete", "continuous"],
        default=None,
        help=(
            "Optional diffusion time mode stored in output metadata. If "
            "omitted, an existing metrics file is used when available."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            value = json.load(f)
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> int:
    args = parse_args()
    metrics_path = (
        args.metrics_path
        if args.metrics_path is not None
        else default_metrics_path(args.samples_path)
    )
    previous_metrics = load_json(metrics_path) or {}
    target_rows, target_formulas, sample_rows = load_sample_rows(
        args.samples_path,
    )
    sample_times = resolve_sample_times_from_rows(args.sample_times, sample_rows)
    validate_sample_rows(target_rows, sample_rows, sample_times)
    store_points = resolve_store_points(sample_times, args.store_gap)
    top_k = resolve_top_k(args.topk)
    metrics = metrics_from_sample_rows(
        target_rows=target_rows,
        target_formulas=target_formulas,
        sample_rows=sample_rows,
        sample_times=sample_times,
        store_gap=args.store_gap,
        store_points=store_points,
        top_k=top_k,
        num_steps=(
            int(args.num_steps)
            if args.num_steps is not None
            else previous_metrics.get("num_steps")
        ),
        num_backward_steps=(
            int(args.num_backward_steps)
            if args.num_backward_steps is not None
            else previous_metrics.get("num_backward_steps")
        ),
        extra={
            "time_mode": (
                args.time_mode
                if args.time_mode is not None
                else previous_metrics.get("time_mode")
            ),
            "source_samples_path": str(args.samples_path),
            "num_rows": int(len(target_rows)),
        },
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Wrote metrics to {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
