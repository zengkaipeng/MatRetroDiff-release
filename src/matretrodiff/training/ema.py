from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable

import torch
from torch import nn


def build_ema_scheduler_from_config(
    config: dict | None,
) -> Callable[[int], float] | None:
    if config is None:
        return None

    schedule = str(config.get("schedule", "cosine_ramp"))
    min_scale = float(config.get("min_scale", 0.0))
    max_scale = float(config.get("max_scale", 1.0))
    if not 0.0 <= min_scale <= max_scale:
        raise ValueError("EMA scheduler needs 0 <= min_scale <= max_scale.")

    if schedule in {"constant", "const"}:
        return lambda _step: max_scale

    if "step_upper" not in config:
        return None

    step_start = int(config.get("step_start", 0))
    step_upper = int(config["step_upper"])
    if step_upper <= step_start:
        raise ValueError("EMA scheduler needs step_upper > step_start.")

    def _alpha(step: int) -> float:
        if step < step_start:
            return 0.0
        if step >= step_upper:
            return 1.0
        return (step - step_start) / (step_upper - step_start)

    if schedule in {"linear", "linear_ramp"}:
        return lambda step: min_scale + (max_scale - min_scale) * _alpha(step)
    if schedule in {"cosine", "cosine_ramp"}:
        return lambda step: min_scale + 0.5 * (
            max_scale - min_scale
        ) * (1.0 - math.cos(math.pi * _alpha(step)))
    raise ValueError(f"Unsupported EMA schedule {schedule!r}.")


class EMAWrapper:
    """Single-card EMA helper for model weights and floating buffers."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        lambda_scheduler: Callable[[int], float] | None = None,
    ):
        self.model = model
        self.decay = float(decay)
        self.lambda_scheduler = lambda_scheduler
        self.backup: dict[str, torch.Tensor] = {}
        self.shadow_params: dict[str, torch.Tensor] = {}
        self.shadow_buffers: dict[str, torch.Tensor] = {}
        self.update_counts = 0
        self.param_items = [
            (name, param)
            for name, param in model.named_parameters()
            if param.is_floating_point() or param.is_complex()
        ]
        self.buffer_items = [
            (name, buff)
            for name, buff in model.named_buffers()
            if buff.is_floating_point() or buff.is_complex()
        ]

    def as_state_dict(self) -> dict[str, torch.Tensor]:
        state = {}
        for name, value in self.shadow_params.items():
            state[name] = value.clone()
        for name, value in self.shadow_buffers.items():
            state[name] = value.clone()
        return state

    def from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        step: int,
    ) -> None:
        param_names = {name for name, _ in self.param_items}
        buffer_names = {name for name, _ in self.buffer_items}
        for name, value in state_dict.items():
            if name in param_names:
                self.shadow_params[name] = value.detach().clone()
            if name in buffer_names:
                self.shadow_buffers[name] = value.detach().clone()
        self.update_counts = int(step)

    @torch.no_grad()
    def direct_copy_from_online(self) -> None:
        for name, param in self.param_items:
            self.shadow_params[name] = param.detach().clone()
        for name, buff in self.buffer_items:
            self.shadow_buffers[name] = buff.detach().clone()

    @torch.no_grad()
    def lerp_with_online(self, decay: float) -> None:
        if not self.shadow_params and not self.shadow_buffers:
            self.direct_copy_from_online()
            return
        for name, param in self.param_items:
            if name in self.shadow_params:
                self.shadow_params[name].lerp_(param.detach(), 1.0 - decay)
        for name, buff in self.buffer_items:
            if name in self.shadow_buffers:
                self.shadow_buffers[name].lerp_(buff.detach(), 1.0 - decay)

    @torch.no_grad()
    def update(self) -> None:
        self.update_counts += 1
        if not self.shadow_params and not self.shadow_buffers:
            self.direct_copy_from_online()
            return
        scale = 1.0
        if self.lambda_scheduler is not None:
            scale = float(self.lambda_scheduler(self.update_counts))
        decay = self.decay * scale
        if decay <= 0.0:
            self.direct_copy_from_online()
        else:
            self.lerp_with_online(decay)

    @torch.no_grad()
    def switch_ema_to_online(self) -> None:
        if not self.shadow_params and not self.shadow_buffers:
            raise RuntimeError("EMA weights are not initialized.")
        if self.backup:
            raise RuntimeError("EMA backup already exists.")

        for name, param in self.model.named_parameters():
            self.backup[name] = param.detach().clone()
            if name in self.shadow_params:
                param.data.copy_(self.shadow_params[name])
        for name, buff in self.model.named_buffers():
            self.backup[name] = buff.detach().clone()
            if name in self.shadow_buffers:
                buff.data.copy_(self.shadow_buffers[name])

    @torch.no_grad()
    def recover_online(self) -> None:
        if not self.backup:
            raise RuntimeError("No EMA backup exists.")
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        for name, buff in self.model.named_buffers():
            if name in self.backup:
                buff.data.copy_(self.backup[name])
        self.backup = {}

    @contextmanager
    def apply_ema_weights(self):
        self.switch_ema_to_online()
        try:
            yield
        finally:
            self.recover_online()


def create_ema_wrapper(
    model: nn.Module,
    config: dict,
) -> EMAWrapper:
    if "decay" not in config:
        raise ValueError("EMA config requires decay.")
    return EMAWrapper(
        model=model,
        decay=float(config["decay"]),
        lambda_scheduler=build_ema_scheduler_from_config(config),
    )
