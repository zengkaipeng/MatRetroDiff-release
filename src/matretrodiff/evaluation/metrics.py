from __future__ import annotations

from collections import Counter

import torch
from torch.utils.data import DataLoader

from matretrodiff.diffusion.usd3 import DiscreteUSD3Scheduler
from matretrodiff.models import MaterialDiffusionBackbone
from matretrodiff.sampling import (
    USD3SamplingConfig,
    USD3StaticSamplingCache,
    sample_usd3_batch,
    sample_usd3_batch_repeated,
)
from matretrodiff.utils.progress import progress_iter

COMBO_TOPK_VALUES = (1, 2, 3, 4, 5)


def combo_top1_metrics(
    pred_indices: torch.Tensor,
    target_indices: torch.Tensor,
    target_formulas: tuple[str, ...] | list[str] | None = None,
) -> dict[str, float]:
    """Compute Combo@1; sampled sets with repeated IDs count as misses."""

    if pred_indices.shape != target_indices.shape:
        raise ValueError(
            "pred_indices and target_indices must have the same shape: "
            f"{tuple(pred_indices.shape)} != {tuple(target_indices.shape)}"
        )
    pred_cpu = pred_indices.detach().cpu().long()
    target_cpu = target_indices.detach().cpu().long()
    target_solution_sets = _target_solution_sets(
        target_cpu,
        target_formulas,
    )
    hits = 0
    for row_idx, pred_row in enumerate(pred_cpu):
        pred_values = [value for value in pred_row.tolist() if int(value) != 0]
        if len(pred_values) != len(set(int(value) for value in pred_values)):
            continue
        pred_set = tuple(sorted(int(value) for value in pred_values))
        hits += int(pred_set in target_solution_sets[row_idx])
    total = int(target_cpu.size(0))
    combo = hits / max(total, 1) * 100.0
    return {
        "combo_1": combo,
        "valid": float(total),
    }


def _non_empty_tuple(indices: torch.Tensor) -> tuple[int, ...]:
    return tuple(
        sorted(
            _non_empty_set(indices),
        ),
    )


def _non_empty_set(indices: torch.Tensor) -> set[int]:
    return {
        int(value)
        for value in indices.detach().cpu().tolist()
        if int(value) != 0
    }


def _target_solution_sets(
    target_indices: torch.Tensor,
    target_formulas: tuple[str, ...] | list[str] | None = None,
) -> list[set[tuple[int, ...]]]:
    target_keys = [_non_empty_tuple(row) for row in target_indices]
    if target_formulas is None:
        return [{key} for key in target_keys]
    if len(target_formulas) != len(target_keys):
        raise ValueError(
            "target_formulas and target_indices must have matching rows: "
            f"{len(target_formulas)} != {len(target_keys)}"
        )
    by_formula: dict[str, set[tuple[int, ...]]] = {}
    for formula, key in zip(target_formulas, target_keys):
        by_formula.setdefault(str(formula), set()).add(key)
    return [by_formula[str(formula)] for formula in target_formulas]


def rank_sampled_sets(
    samples: list[torch.Tensor],
) -> list[list[dict[str, object]]]:
    """Rank sampled sets after dropping draws with repeated non-empty IDs."""
    if not samples:
        return []
    if any(sample.dim() != 2 for sample in samples):
        raise ValueError("Each sample batch must have shape (rows, slots).")
    n_rows = int(samples[0].size(0))
    for sample in samples:
        if int(sample.size(0)) != n_rows:
            raise ValueError("All sample batches must have the same rows.")
    return rank_repeated_sample_tensor(torch.stack(samples, dim=1))


def rank_repeated_sample_tensor(
    samples: torch.Tensor,
) -> list[list[dict[str, object]]]:
    if samples.dim() != 3:
        raise ValueError(
            "samples must have shape (batch, repeats, slots), got "
            f"{tuple(samples.shape)}"
        )
    return rank_repeated_sample_rows(samples.detach().cpu().tolist())


def rank_repeated_sample_rows(
    samples: list[list[list[int]]],
) -> list[list[dict[str, object]]]:
    """Rank repeated sets by frequency after dropping invalid draws.

    A draw is invalid when it repeats a non-empty precursor index. Padding
    index 0 is ignored, and a draw containing only padding remains valid.
    """

    if not samples:
        return []
    n_samples = len(samples[0])
    if any(len(row_samples) != n_samples for row_samples in samples):
        raise ValueError("All rows must have the same number of samples.")
    n_rows = len(samples)
    counters = [Counter() for _row in range(n_rows)]
    first_seen: list[dict[tuple[int, ...], int]] = [
        {}
        for _row in range(n_rows)
    ]
    for row_idx, row_samples in enumerate(samples):
        for sample_idx, sample in enumerate(row_samples):
            values = [int(value) for value in sample if int(value) != 0]
            if len(values) != len(set(values)):
                continue
            key = tuple(sorted(values))
            counters[row_idx][key] += 1
            first_seen[row_idx].setdefault(key, sample_idx)

    ranked: list[list[dict[str, object]]] = []
    for row_idx, counter in enumerate(counters):
        rows = [
            {
                "indices": key,
                "freq": int(freq),
                "first_seen": int(first_seen[row_idx][key]),
            }
            for key, freq in counter.items()
        ]
        rows.sort(
            key=lambda item: (
                -int(item["freq"]),
                int(item["first_seen"]),
            ),
        )
        ranked.append(rows)
    return ranked


def combo_topk_metrics(
    ranked_rows: list[list[dict[str, object]]],
    target_indices: torch.Tensor,
    target_formulas: tuple[str, ...] | list[str] | None = None,
    top_k: tuple[int, ...] = COMBO_TOPK_VALUES,
) -> dict[str, float]:
    top_k = tuple(sorted({int(k) for k in top_k}))
    if not top_k or top_k[0] <= 0:
        raise ValueError("top_k must contain positive ranks.")
    max_k = max(top_k)
    target_cpu = target_indices.detach().cpu().long()
    if len(ranked_rows) != int(target_cpu.size(0)):
        raise ValueError("ranked rows and targets must have matching rows.")
    target_solution_sets = _target_solution_sets(
        target_cpu,
        target_formulas,
    )
    hits = {k: 0 for k in top_k}
    rr_sum_at_k = 0.0
    rr_sum_full = 0.0
    for row_idx, ranked in enumerate(ranked_rows):
        valid_targets = target_solution_sets[row_idx]
        rank_full = None
        for pred_idx, item in enumerate(ranked, start=1):
            if item["indices"] in valid_targets:
                rank_full = pred_idx
                break
        if rank_full is not None:
            rr_sum_full += 1.0 / rank_full
        if rank_full is not None and rank_full <= max_k:
            rr_sum_at_k += 1.0 / rank_full
            for k in top_k:
                if k < rank_full:
                    continue
                hits[k] += 1
    total = int(target_cpu.size(0))
    metrics: dict[str, float] = {
        "valid": float(total),
    }
    for k in top_k:
        value = hits[k] / max(total, 1) * 100.0
        metrics[f"combo_{k}"] = value
    mrr_at_k = rr_sum_at_k / max(total, 1)
    metrics["mrr"] = mrr_at_k
    metrics[f"mrr_at_{max_k}"] = mrr_at_k
    metrics["mrr_full"] = rr_sum_full / max(total, 1)
    return metrics


@torch.no_grad()
def evaluate_combo_top1(
    model: MaterialDiffusionBackbone,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3SamplingConfig,
    device: torch.device,
    show_progress: bool = False,
    desc: str = "val",
) -> dict[str, float]:
    """Sample once per validation row and compute approximate Combo@1."""

    pred_rows = []
    target_rows = []
    target_formulas = []
    static_cache = USD3StaticSamplingCache()
    for batch in progress_iter(loader, show_progress, desc):
        pred = sample_usd3_batch(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            config=config,
            device=device,
            static_cache=static_cache,
        )
        pred_rows.append(pred.cpu())
        target_rows.append(batch.precursor_indices.cpu())
        target_formulas.extend(batch.target_formulas)
    if not pred_rows:
        return {
            "combo_1": 0.0,
            "valid": 0.0,
        }
    return combo_top1_metrics(
        torch.cat(pred_rows, dim=0),
        torch.cat(target_rows, dim=0),
        target_formulas=target_formulas,
    )


@torch.no_grad()
def evaluate_combo_topk_repeated(
    model: MaterialDiffusionBackbone,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3SamplingConfig,
    device: torch.device,
    sample_times: int,
    show_progress: bool = False,
    desc: str = "val",
) -> dict[str, float]:
    """Sample many times, drop invalid draws, and score ranked sets."""

    if sample_times < 50:
        raise ValueError("sample_times must be >= 50 for top-k evaluation.")
    all_ranked = []
    target_rows = []
    target_formulas = []
    static_cache = USD3StaticSamplingCache()
    for batch in progress_iter(loader, show_progress, desc):
        samples = sample_usd3_batch_repeated(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            config=config,
            device=device,
            num_samples=sample_times,
            static_cache=static_cache,
        ).cpu()
        all_ranked.extend(rank_repeated_sample_tensor(samples))
        target_rows.append(batch.precursor_indices.cpu())
        target_formulas.extend(batch.target_formulas)
    if not target_rows:
        return combo_topk_metrics([], torch.empty((0, 0), dtype=torch.long))
    return combo_topk_metrics(
        all_ranked,
        torch.cat(target_rows, dim=0),
        target_formulas=target_formulas,
    )
