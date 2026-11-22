from __future__ import annotations

import argparse
import warnings

import torch
from torch.utils.data import DataLoader


def warmup_epochs(args: argparse.Namespace) -> int:
    return max(0, int(getattr(args, "warmup", 0) or 0))


def lr_decay_start_epoch(args: argparse.Namespace) -> int:
    requested = max(0, int(getattr(args, "lr_decay_start", 0) or 0))
    warmup = warmup_epochs(args)
    if 0 < requested < warmup:
        warnings.warn(
            "lr_decay_start precedes warmup; clamping it to the warmup "
            f"endpoint ({warmup}).",
            RuntimeWarning,
            stacklevel=2,
        )
    return max(warmup, requested)


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> torch.optim.lr_scheduler.ExponentialLR:
    return torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=float(args.lrgamma),
    )


def create_warmup_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_iters: int,
    warmup_factor: float = 5e-2,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_iters = max(1, int(warmup_iters))

    def lr_lambda(step: int) -> float:
        if step >= warmup_iters:
            return 1.0
        alpha = float(step) / float(warmup_iters)
        return warmup_factor * (1.0 - alpha) + alpha

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def is_warmup_epoch(epoch: int, args: argparse.Namespace) -> bool:
    return int(epoch) <= warmup_epochs(args)


def create_epoch_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    args: argparse.Namespace,
    epoch: int,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if not is_warmup_epoch(epoch, args):
        return None
    return create_warmup_lr_scheduler(
        optimizer,
        warmup_iters=max(len(loader) - 1, 1),
    )


def step_epoch_lr_scheduler(
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    args: argparse.Namespace,
    epoch: int,
) -> bool:
    if lr_scheduler is None or int(epoch) <= lr_decay_start_epoch(args):
        return False
    lr_scheduler.step()
    return True
