from __future__ import annotations

import torch


def sample_categorical(prob: torch.Tensor) -> torch.Tensor:
    """Sample class indices from probabilities in the last dimension."""

    if prob.dim() < 1:
        raise ValueError("prob must have at least one dimension.")
    if not prob.is_floating_point():
        raise TypeError(f"prob must be floating point, got {prob.dtype}")
    flat = prob.flatten(end_dim=-2)
    return torch.multinomial(flat, num_samples=1).view(prob.shape[:-1])


def index_last_dim(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather `values[..., index]` for each leading position."""

    if values.shape[:-1] != index.shape:
        raise ValueError(
            "index shape must match values leading dims: "
            f"{tuple(index.shape)} != {tuple(values.shape[:-1])}"
        )
    if index.dtype != torch.long:
        index = index.long()
    return values.gather(dim=-1, index=index.unsqueeze(-1)).squeeze(-1)


def broadcast_marginal(
    marginal: torch.Tensor | None,
    target_shape: torch.Size | tuple[int, ...],
    num_classes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a marginal tensor shaped `target_shape + (num_classes,)`.

    `marginal=None` means a uniform distribution over every precursor class.
    Class `0` is not special here; it is sampled like any other valid state.
    """

    shape = tuple(target_shape)
    if marginal is None:
        return torch.full(
            (*shape, num_classes),
            1.0 / num_classes,
            device=device,
            dtype=dtype,
        )

    marginal = marginal.to(device=device, dtype=dtype)
    if marginal.dim() == 1:
        if marginal.numel() != num_classes:
            raise ValueError(
                "marginal length must match num_classes: "
                f"{marginal.numel()} != {num_classes}"
            )
        return marginal.view(*([1] * len(shape)), num_classes).expand(
            *shape,
            num_classes,
        )

    if marginal.shape != (*shape, num_classes):
        raise ValueError(
            "batched marginal must have shape target_shape + classes: "
            f"{tuple(marginal.shape)} != {(*shape, num_classes)}"
        )
    return marginal


def validate_marginal(
    marginal: torch.Tensor,
    num_classes: int,
    atol: float = 1e-5,
) -> None:
    if marginal.shape[-1] != num_classes:
        raise ValueError(
            "marginal class dimension must match num_classes: "
            f"{marginal.shape[-1]} != {num_classes}"
        )
    if not marginal.is_floating_point():
        raise TypeError(
            f"marginal must be floating point, got {marginal.dtype}"
        )
    if bool((marginal < 0).any()):
        raise ValueError("marginal probabilities must be non-negative.")
    sums = marginal.sum(dim=-1)
    ones = torch.ones_like(sums)
    if not torch.allclose(sums, ones, atol=atol):
        raise ValueError("marginal probabilities must sum to one.")
