from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .metrics import combo_topk_metrics, rank_repeated_sample_tensor


def default_metrics_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".metrics.json")


def resolve_store_points(
    sample_times: int,
    store_gap: int,
) -> list[int]:
    sample_times = int(sample_times)
    store_gap = int(store_gap)
    if sample_times < 100:
        raise ValueError("--sample-times must be at least 100.")
    if store_gap < 100:
        raise ValueError("--store-gap must be at least 100.")
    if store_gap % 100 != 0:
        raise ValueError("--store-gap must be a multiple of 100.")
    points = list(range(store_gap, sample_times + 1, store_gap))
    if not points or points[-1] != sample_times:
        points.append(sample_times)
    return points


def resolve_top_k(topk: int) -> tuple[int, ...]:
    topk = int(topk)
    if topk <= 0:
        raise ValueError("--topk must be positive.")
    return tuple(range(1, topk + 1))


def resolve_sample_times_from_rows(
    requested_sample_times: int | None,
    sample_rows: list[list[list[int]]],
) -> int:
    available = min(len(row) for row in sample_rows)
    if requested_sample_times is None:
        sample_times = available
    else:
        sample_times = int(requested_sample_times)
    if sample_times > available:
        raise ValueError(
            f"--sample-times={sample_times} exceeds available samples "
            f"per row ({available})."
        )
    if sample_times < 100:
        raise ValueError("--sample-times must be at least 100.")
    return sample_times


def validate_sample_rows(
    target_rows: list[list[int]],
    sample_rows: list[list[list[int]]],
    sample_times: int,
) -> None:
    target_widths = {len(row) for row in target_rows}
    if len(target_widths) != 1:
        raise ValueError("Ground-truth rows do not share one set width.")
    target_width = next(iter(target_widths))
    for row_idx, samples in enumerate(sample_rows):
        if len(samples) < sample_times:
            raise ValueError(
                f"Row {row_idx} has only {len(samples)} samples; "
                f"requested {sample_times}."
            )
        sample_widths = {len(sample) for sample in samples[:sample_times]}
        if sample_widths != {target_width}:
            raise ValueError(
                f"Row {row_idx} sample widths {sorted(sample_widths)} "
                f"do not match target width {target_width}."
            )


def sample_rows_to_tensor(
    sample_rows: list[list[list[int]]],
    point: int,
) -> torch.Tensor:
    return torch.tensor(
        [
            samples[:point]
            for samples in sample_rows
        ],
        dtype=torch.long,
    )


def repeated_metrics_payload(
    ranked_by_sample_time: dict[int, list[list[dict[str, object]]]],
    target: torch.Tensor,
    target_formulas: list[str] | tuple[str, ...],
    sample_times: int,
    store_gap: int,
    store_points: list[int],
    top_k: tuple[int, ...],
    num_steps: int | None = None,
    num_backward_steps: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "sample_post_process": "drop_invalid",
        "num_steps": None if num_steps is None else int(num_steps),
        "num_backward_steps": (
            None if num_backward_steps is None else int(num_backward_steps)
        ),
        "sample_times": int(sample_times),
        "store_gap": int(store_gap),
        "store_points": [int(point) for point in store_points],
        "topk": int(max(top_k)),
        "metrics_by_sample_time": {
            str(point): combo_topk_metrics(
                ranked_by_sample_time[int(point)],
                target,
                target_formulas=target_formulas,
                top_k=top_k,
            )
            for point in store_points
        },
    }
    if extra:
        metrics.update(extra)
    return metrics


def metrics_from_sample_rows(
    target_rows: list[list[int]],
    target_formulas: list[str],
    sample_rows: list[list[list[int]]],
    sample_times: int,
    store_gap: int,
    store_points: list[int],
    top_k: tuple[int, ...],
    num_steps: int | None = None,
    num_backward_steps: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target = torch.tensor(target_rows, dtype=torch.long)
    ranked_by_sample_time = {
        int(point): rank_repeated_sample_tensor(
            sample_rows_to_tensor(sample_rows, int(point)),
        )
        for point in store_points
    }
    return repeated_metrics_payload(
        ranked_by_sample_time=ranked_by_sample_time,
        target=target,
        target_formulas=target_formulas,
        sample_times=sample_times,
        store_gap=store_gap,
        store_points=store_points,
        top_k=top_k,
        num_steps=num_steps,
        num_backward_steps=num_backward_steps,
        extra=extra,
    )
