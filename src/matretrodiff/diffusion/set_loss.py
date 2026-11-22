from __future__ import annotations

from dataclasses import dataclass

import torch

from matretrodiff.utils.tensor_dataclass import TensorDataclassMixin
from matretrodiff.training.matching import (
    AssignmentResult,
    batched_linear_sum_assignment,
    classification_match_cost,
    gather_targets_by_assignment,
)

from .usd3 import DiscreteUSD3Scheduler, USD3LossTerms


@dataclass(frozen=True)
class MatchedUSD3LossOutput(TensorDataclassMixin):
    loss: torch.Tensor
    vlb_loss: torch.Tensor
    ce_loss: torch.Tensor
    assignment: AssignmentResult
    matched_targets: torch.Tensor
    terms: USD3LossTerms


def _reduce_per_sample(
    values: torch.Tensor,
    reduction: str,
) -> torch.Tensor:
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"Unknown reduction={reduction!r}")


def order_target_indices_empty_last(
    target_indices: torch.Tensor,
    empty_index: int = 0,
) -> torch.Tensor:
    """Sort non-empty target labels and move empty labels to the end."""

    if target_indices.dim() != 2:
        raise ValueError(
            "target_indices must have shape (batch, slots), got "
            f"{tuple(target_indices.shape)}"
        )
    if target_indices.dtype != torch.long:
        target_indices = target_indices.long()
    sentinel = torch.iinfo(target_indices.dtype).max
    sentinel_tensor = torch.full_like(target_indices, sentinel)
    empty_tensor = torch.full_like(target_indices, int(empty_index))
    masked = torch.where(
        target_indices.eq(int(empty_index)),
        sentinel_tensor,
        target_indices,
    )
    ordered = torch.sort(masked, dim=1).values
    return torch.where(ordered.eq(sentinel), empty_tensor, ordered)


def _identity_assignment(
    target_indices: torch.Tensor,
    dtype: torch.dtype,
) -> AssignmentResult:
    batch_size = int(target_indices.size(0))
    num_slots = int(target_indices.size(1))
    rows = torch.arange(
        num_slots,
        dtype=torch.long,
        device=target_indices.device,
    ).expand(batch_size, -1)
    return AssignmentResult(
        row_indices=rows,
        col_indices=rows,
        total_cost=torch.zeros(
            batch_size,
            dtype=dtype,
            device=target_indices.device,
        ),
    )


def matched_usd3_star_loss(
    logits: torch.Tensor,
    x_t: torch.Tensor,
    x_0: torch.Tensor,
    t: torch.Tensor,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor | None = None,
    coeff_ce: float = 1.0,
    coeff_vlb: float = 1.0,
    simplified_vlb: bool = False,
    reduction: str = "mean",
) -> MatchedUSD3LossOutput:
    """USD3* loss for unordered fixed-size precursor sets.

    Matching is solved from CE costs exactly as DETR does. The matched clean
    target labels are then used for both CE and exact VLB terms. Empty
    precursor labels are never masked; index 0 remains a valid class.
    """

    if logits.dim() != 3:
        raise ValueError(
            "logits must have shape (batch, slots, classes), got "
            f"{tuple(logits.shape)}"
        )
    if x_t.shape != x_0.shape or x_t.shape != logits.shape[:2]:
        raise ValueError(
            "x_t and x_0 must match logits batch/slot shape: "
            f"{tuple(x_t.shape)}, {tuple(x_0.shape)}, "
            f"{tuple(logits.shape[:2])}"
        )
    cost = classification_match_cost(logits, x_0)
    assignment = batched_linear_sum_assignment(cost)
    matched_targets = gather_targets_by_assignment(x_0, assignment)
    terms = scheduler.loss_terms(
        logits=logits,
        x_t=x_t,
        x_0=matched_targets,
        t=t,
        marginal=marginal,
        simplified_vlb=simplified_vlb,
    )
    ce_per_sample = terms.ce_per_slot.view(logits.size(0), -1).sum(dim=1)
    vlb_per_sample = terms.vlb_per_slot.view(logits.size(0), -1).sum(dim=1)
    ce_loss = _reduce_per_sample(ce_per_sample, reduction)
    vlb_loss = _reduce_per_sample(vlb_per_sample, reduction)
    loss = float(coeff_vlb) * vlb_loss + float(coeff_ce) * ce_loss
    return MatchedUSD3LossOutput(
        loss=loss,
        vlb_loss=vlb_loss,
        ce_loss=ce_loss,
        assignment=assignment,
        matched_targets=matched_targets,
        terms=terms,
    )


def ordered_usd3_star_loss(
    logits: torch.Tensor,
    x_t: torch.Tensor,
    x_0: torch.Tensor,
    t: torch.Tensor,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor | None = None,
    coeff_ce: float = 1.0,
    coeff_vlb: float = 1.0,
    simplified_vlb: bool = False,
    reduction: str = "mean",
) -> MatchedUSD3LossOutput:
    """USD3* loss for deterministic ordered precursor slots.

    The caller should pass `x_0` after applying
    `order_target_indices_empty_last`; this function intentionally performs no
    Hungarian matching.
    """

    if logits.dim() != 3:
        raise ValueError(
            "logits must have shape (batch, slots, classes), got "
            f"{tuple(logits.shape)}"
        )
    if x_t.shape != x_0.shape or x_t.shape != logits.shape[:2]:
        raise ValueError(
            "x_t and x_0 must match logits batch/slot shape: "
            f"{tuple(x_t.shape)}, {tuple(x_0.shape)}, "
            f"{tuple(logits.shape[:2])}"
        )
    terms = scheduler.loss_terms(
        logits=logits,
        x_t=x_t,
        x_0=x_0,
        t=t,
        marginal=marginal,
        simplified_vlb=simplified_vlb,
    )
    ce_per_sample = terms.ce_per_slot.view(logits.size(0), -1).sum(dim=1)
    vlb_per_sample = terms.vlb_per_slot.view(logits.size(0), -1).sum(dim=1)
    ce_loss = _reduce_per_sample(ce_per_sample, reduction)
    vlb_loss = _reduce_per_sample(vlb_per_sample, reduction)
    loss = float(coeff_vlb) * vlb_loss + float(coeff_ce) * ce_loss
    return MatchedUSD3LossOutput(
        loss=loss,
        vlb_loss=vlb_loss,
        ce_loss=ce_loss,
        assignment=_identity_assignment(x_0, logits.dtype),
        matched_targets=x_0,
        terms=terms,
    )
