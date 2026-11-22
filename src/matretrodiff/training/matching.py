from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from matretrodiff.utils.tensor_dataclass import TensorDataclassMixin


@dataclass(frozen=True)
class AssignmentResult(TensorDataclassMixin):
    """Batched square assignment result.

    `col_indices[b, row]` gives the target column matched to prediction row
    `row` for batch item `b`.
    """

    row_indices: torch.Tensor
    col_indices: torch.Tensor
    total_cost: torch.Tensor


@dataclass(frozen=True)
class MatchLossOutput(TensorDataclassMixin):
    loss: torch.Tensor
    assignment: AssignmentResult
    matched_targets: torch.Tensor
    matched_cost: torch.Tensor


def _validate_square_cost(cost: torch.Tensor) -> tuple[int, int]:
    if cost.dim() != 3:
        raise ValueError(
            "cost must have shape (batch, rows, cols), got "
            f"{tuple(cost.shape)}"
        )
    if cost.size(1) != cost.size(2):
        raise ValueError(
            "cost must be square for fixed one-to-one matching, got "
            f"{tuple(cost.shape)}"
        )
    if not cost.is_floating_point():
        raise TypeError(
            f"cost must be a floating point tensor, got {cost.dtype}"
        )
    return int(cost.size(0)), int(cost.size(1))


def batched_linear_sum_assignment(cost: torch.Tensor) -> AssignmentResult:
    """Solve batched square assignments with DETR-style Hungarian matching.

    As in DETR, matching is solved outside the gradient path: the cost matrix
    is detached, moved to CPU, solved with
    `scipy.optimize.linear_sum_assignment`, then the assignment indices are
    moved back to the input device. Gradients still flow through the selected
    loss terms computed after matching.
    """

    batch_size, num_items = _validate_square_cost(cost)
    if num_items == 0:
        empty = torch.empty(
            (batch_size, 0),
            dtype=torch.long,
            device=cost.device,
        )
        return AssignmentResult(
            row_indices=empty,
            col_indices=empty,
            total_cost=torch.zeros(
                batch_size,
                dtype=cost.dtype,
                device=cost.device,
            ),
        )

    cost_cpu = cost.detach().cpu()
    row_assignments = []
    col_assignments = []
    for sample_cost in cost_cpu:
        row_idx, col_idx = linear_sum_assignment(sample_cost.numpy())
        row_assignments.append(torch.as_tensor(row_idx, dtype=torch.long))
        col_assignments.append(torch.as_tensor(col_idx, dtype=torch.long))

    row_indices = torch.stack(row_assignments, dim=0).to(
        device=cost.device,
    )
    col_indices_by_solver_row = torch.stack(col_assignments, dim=0).to(
        device=cost.device,
    )
    expected_rows = torch.arange(
        num_items,
        dtype=torch.long,
        device=cost.device,
    ).expand(batch_size, -1)
    if not torch.equal(
        row_indices,
        expected_rows,
    ):
        col_indices = torch.empty_like(col_indices_by_solver_row)
        col_indices.scatter_(
            dim=1,
            index=row_indices,
            src=col_indices_by_solver_row,
        )
    else:
        col_indices = col_indices_by_solver_row
    row_indices = expected_rows
    total_cost = (
        cost.gather(dim=2, index=col_indices.unsqueeze(-1))
        .squeeze(-1)
        .sum(dim=1)
    )
    return AssignmentResult(
        row_indices=row_indices,
        col_indices=col_indices,
        total_cost=total_cost,
    )


def classification_match_cost(
    logits: torch.Tensor,
    target_indices: torch.Tensor,
) -> torch.Tensor:
    """Build pairwise cross-entropy costs for permutation-invariant matching.

    Args:
        logits: Prediction scores shaped `(batch, slots, num_classes)`.
        target_indices: Target class IDs shaped `(batch, slots)`.

    Returns:
        Cost tensor shaped `(batch, slots, slots)`, where each entry is the
        negative log probability for assigning one prediction slot to one
        target slot. Target class `0` is handled like every other class.
    """

    if logits.dim() != 3:
        raise ValueError(
            "logits must have shape (batch, slots, classes), got "
            f"{tuple(logits.shape)}"
        )
    if target_indices.dim() != 2:
        raise ValueError(
            "target_indices must have shape (batch, slots), got "
            f"{tuple(target_indices.shape)}"
        )
    if logits.shape[:2] != target_indices.shape:
        raise ValueError(
            "logits and target_indices must agree on batch and slot "
            "dimensions: "
            f"{tuple(logits.shape[:2])} != {tuple(target_indices.shape)}"
        )
    if target_indices.dtype != torch.long:
        target_indices = target_indices.long()

    log_probs = F.log_softmax(logits, dim=-1)
    gather_index = target_indices.unsqueeze(1).expand(-1, logits.size(1), -1)
    return -log_probs.gather(dim=2, index=gather_index)


def gather_targets_by_assignment(
    target_indices: torch.Tensor,
    assignment: AssignmentResult,
) -> torch.Tensor:
    if target_indices.dim() != 2:
        raise ValueError(
            "target_indices must have shape (batch, slots), got "
            f"{tuple(target_indices.shape)}"
        )
    if assignment.col_indices.shape != target_indices.shape:
        raise ValueError(
            "assignment columns must match target_indices shape: "
            f"{tuple(assignment.col_indices.shape)} != "
            f"{tuple(target_indices.shape)}"
        )
    return target_indices.gather(dim=1, index=assignment.col_indices)


def permutation_invariant_cross_entropy(
    logits: torch.Tensor,
    target_indices: torch.Tensor,
    reduction: str = "mean",
) -> MatchLossOutput:
    """Cross-entropy after optimal fixed-size slot matching.

    This is suitable for fixed-size diffusion outputs where every slot is
    valid and `0` is the empty precursor class, not a padding label.
    """

    if reduction not in {"mean", "sum", "none"}:
        raise ValueError(f"Unknown reduction={reduction!r}")

    cost = classification_match_cost(logits, target_indices)
    assignment = batched_linear_sum_assignment(cost.detach())
    matched_cost = cost.gather(
        dim=2,
        index=assignment.col_indices.unsqueeze(-1),
    ).squeeze(-1)
    per_sample_loss = matched_cost.mean(dim=1)
    if reduction == "mean":
        loss = per_sample_loss.mean()
    elif reduction == "sum":
        loss = per_sample_loss.sum()
    else:
        loss = per_sample_loss

    return MatchLossOutput(
        loss=loss,
        assignment=assignment,
        matched_targets=gather_targets_by_assignment(
            target_indices,
            assignment,
        ),
        matched_cost=matched_cost,
    )
