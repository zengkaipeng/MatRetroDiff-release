from __future__ import annotations

import argparse
from typing import Any

import torch

from matretrodiff.training.ema import EMAWrapper
from matretrodiff.training.lr import warmup_epochs


def resolve_eval_sample_time(raw_value: int) -> int:
    if raw_value <= 0:
        raise ValueError("--eval-sample-time must be positive.")
    if raw_value != 1 and raw_value < 50:
        print(
            "--eval-sample-time < 50 does not support top-k/MRR; "
            f"resolved {raw_value} to 1.",
            flush=True,
        )
        return 1
    return raw_value


def resolve_num_backward_steps(
    raw_value: int | None,
    num_steps: int,
) -> int | None:
    if int(num_steps) < 0:
        raise ValueError("--num-steps must be non-negative.")
    if int(num_steps) == 0:
        if raw_value is None or int(raw_value) <= 0:
            raise ValueError(
                "--num-backward-steps must be a positive integer when "
                "--num-steps=0 continuous-time diffusion is used."
            )
        return int(raw_value)
    if raw_value is None or int(raw_value) <= 0:
        return None
    steps = int(raw_value)
    if steps <= 0:
        return None
    if steps > int(num_steps):
        raise ValueError(
            "--num-backward-steps cannot exceed --num-steps "
            f"({steps} > {int(num_steps)}).",
        )
    return steps


def effective_num_backward_steps(
    resolved_value: int | None,
    num_steps: int,
) -> int:
    if int(num_steps) == 0:
        if resolved_value is None:
            raise ValueError(
                "continuous-time diffusion requires num_backward_steps."
            )
        return int(resolved_value)
    return int(num_steps) if resolved_value is None else int(resolved_value)


def _optimizer_step_value(value: Any) -> int:
    if torch.is_tensor(value):
        if value.numel() != 1:
            return 0
        return int(value.detach().cpu().item())
    if isinstance(value, (int, float)):
        return int(value)
    return 0


def optimizer_step_count(optimizer: torch.optim.Optimizer) -> int:
    steps = [
        _optimizer_step_value(state.get("step"))
        for state in optimizer.state.values()
        if isinstance(state, dict) and "step" in state
    ]
    return max(steps, default=0)


def warmup_state_payload(
    epoch: int,
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer,
    ema: EMAWrapper | None,
) -> dict[str, int | bool]:
    optimizer_steps = optimizer_step_count(optimizer)
    if optimizer_steps == 0 and ema is not None:
        optimizer_steps = int(ema.update_counts)
    n_warmup_epochs = warmup_epochs(args)
    return {
        "optimizer_steps": optimizer_steps,
        "warmup_epochs": n_warmup_epochs,
        "passed_warmup": int(epoch) >= n_warmup_epochs,
    }


def should_save_periodic(
    epoch: int,
    save_start: int,
    save_every: int,
) -> bool:
    if save_every <= 0:
        return False
    start = max(0, int(save_start))
    return epoch > start and (epoch - start) % save_every == 0
