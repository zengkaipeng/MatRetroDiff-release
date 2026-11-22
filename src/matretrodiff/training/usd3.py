from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from matretrodiff.data import DiffusionBatch
from matretrodiff.diffusion.set_loss import (
    MatchedUSD3LossOutput,
    matched_usd3_star_loss,
    order_target_indices_empty_last,
    ordered_usd3_star_loss,
)
from matretrodiff.diffusion.usd3 import DiscreteUSD3Scheduler
from matretrodiff.models.diffusion_backbone import (
    DiffusionBackboneOutput,
    MaterialDiffusionBackbone,
)
from matretrodiff.utils.tensor_dataclass import TensorDataclassMixin

SetLossMode = Literal["matched", "ordered"]


@dataclass(frozen=True)
class USD3TrainingStepOutput(TensorDataclassMixin):
    loss: MatchedUSD3LossOutput
    backbone: DiffusionBackboneOutput
    noisy_indices: torch.Tensor
    time_steps: torch.Tensor


def sample_time_steps(
    batch_size: int,
    num_steps: int,
    device: torch.device,
) -> torch.Tensor:
    if int(num_steps) == 0:
        eps = torch.finfo(torch.float32).eps
        return torch.rand(batch_size, device=device).clamp(eps, 1.0 - eps)
    return torch.randint(
        low=1,
        high=num_steps + 1,
        size=(batch_size,),
        device=device,
    )


def usd3_set_training_step(
    model: MaterialDiffusionBackbone,
    batch: DiffusionBatch,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor | None = None,
    coeff_ce: float = 1.0,
    coeff_vlb: float = 1.0,
    simplified_vlb: bool = False,
    reduction: str = "mean",
    set_loss_mode: SetLossMode = "matched",
) -> USD3TrainingStepOutput:
    """Run the training-only USD3 set generation path.

    The model stays a denoiser. This helper owns the training orchestration:
    sample `t`, sample noisy indices `x_t`, convert indices to material
    tokens, run the backbone, then compute USD3* loss over precursor scores.
    """

    if batch.precursor_library is None:
        raise RuntimeError(
            "USD3 training needs batch.precursor_library to build x_t tokens."
        )

    x_0 = batch.precursor_indices.long()
    if set_loss_mode == "ordered":
        x_0 = order_target_indices_empty_last(
            x_0,
            empty_index=batch.empty_precursor_index,
        )
    elif set_loss_mode != "matched":
        raise ValueError(f"Unknown set_loss_mode={set_loss_mode!r}")
    time_steps = sample_time_steps(
        batch_size=x_0.size(0),
        num_steps=scheduler.num_steps,
        device=x_0.device,
    )
    x_t = scheduler.q_sample(x_0, time_steps, marginal)
    material_set = batch.material_set_from_indices(x_t)
    model_time = scheduler.model_time(time_steps)

    backbone = model(
        material_set=material_set,
        target=batch.target,
        precursor_batch=batch.precursor_library,
        precursor_mask=batch.precursor_library_mask,
        time_steps=model_time,
    )
    logits = backbone.extendable_scores

    loss_fn = (
        ordered_usd3_star_loss
        if set_loss_mode == "ordered"
        else matched_usd3_star_loss
    )
    loss = loss_fn(
        logits=logits,
        x_t=x_t,
        x_0=x_0,
        t=time_steps,
        scheduler=scheduler,
        marginal=marginal,
        coeff_ce=coeff_ce,
        coeff_vlb=coeff_vlb,
        simplified_vlb=simplified_vlb,
        reduction=reduction,
    )
    return USD3TrainingStepOutput(
        loss=loss,
        backbone=backbone,
        noisy_indices=x_t,
        time_steps=time_steps,
    )
