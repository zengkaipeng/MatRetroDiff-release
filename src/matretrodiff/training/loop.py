from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from matretrodiff.diffusion.usd3 import DiscreteUSD3Scheduler
from matretrodiff.models import MaterialDiffusionBackbone
from matretrodiff.training.ema import EMAWrapper
from matretrodiff.training.usd3 import usd3_set_training_step
from matretrodiff.utils.progress import progress_iter


@dataclass(frozen=True)
class USD3TrainEpochConfig:
    coeff_ce: float = 1.0
    coeff_vlb: float = 1.0
    exact_vlb: bool = False
    grad_clip: float = 0.0
    set_loss_mode: str = "matched"


def train_usd3_epoch(
    model: MaterialDiffusionBackbone,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    config: USD3TrainEpochConfig,
    device: torch.device,
    show_progress: bool = False,
    desc: str = "train",
    ema: EMAWrapper | None = None,
    warmup_lr_scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_vlb = 0.0
    n_batches = 0
    for batch in progress_iter(loader, show_progress, desc):
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = usd3_set_training_step(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            coeff_ce=config.coeff_ce,
            coeff_vlb=config.coeff_vlb,
            simplified_vlb=not config.exact_vlb,
            set_loss_mode=config.set_loss_mode,
        )
        out.loss.loss.backward()
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.grad_clip,
            )
        optimizer.step()
        if warmup_lr_scheduler is not None:
            warmup_lr_scheduler.step()
        if ema is not None:
            ema.update()

        total_loss += out.loss.loss.item()
        total_ce += out.loss.ce_loss.item()
        total_vlb += out.loss.vlb_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "ce": total_ce / max(n_batches, 1),
        "vlb": total_vlb / max(n_batches, 1),
    }


@torch.no_grad()
def evaluate_usd3_loss(
    model: MaterialDiffusionBackbone,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3TrainEpochConfig,
    device: torch.device,
    show_progress: bool = False,
    desc: str = "val loss",
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_vlb = 0.0
    n_batches = 0
    for batch in progress_iter(loader, show_progress, desc):
        batch = batch.to(device)
        out = usd3_set_training_step(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            coeff_ce=config.coeff_ce,
            coeff_vlb=config.coeff_vlb,
            simplified_vlb=not config.exact_vlb,
            set_loss_mode=config.set_loss_mode,
        )
        total_loss += out.loss.loss.item()
        total_ce += out.loss.ce_loss.item()
        total_vlb += out.loss.vlb_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "ce": total_ce / max(n_batches, 1),
        "vlb": total_vlb / max(n_batches, 1),
    }
