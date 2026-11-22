from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch

SUPPORTED_NOISE_SCHEDULES = frozenset((
    "constant",
    "cosine",
    "exponential",
    "geometric",
    "linear",
    "loglinear",
))


@dataclass(frozen=True)
class NoiseScheduleConfig:
    schedule_type: str = "cosine"
    min_alphabar: float = 1e-10
    max_beta: float = 250.0
    a: float | None = None
    b: float | None = None
    sigma_min: float = 1e-4
    sigma_max: float = 1.0
    eps: float = 1e-3


def noise_schedule_config_to_dict(
    config: NoiseScheduleConfig,
) -> dict[str, Any]:
    return asdict(config)


def load_noise_schedule_config(path: str | Path) -> NoiseScheduleConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("Noise schedule config must be a JSON object.")

    valid_keys = {field.name for field in fields(NoiseScheduleConfig)}
    unknown = sorted(set(raw) - valid_keys)
    if unknown:
        raise ValueError(
            "Unknown noise schedule config keys: "
            + ", ".join(unknown),
        )
    config = NoiseScheduleConfig(**raw)
    if config.schedule_type not in SUPPORTED_NOISE_SCHEDULES:
        raise ValueError(
            f"Unsupported schedule_type={config.schedule_type!r}",
        )
    return config


def noise_schedule(
    t_step: torch.Tensor,
    num_steps: int,
    s_step: torch.Tensor | None = None,
    config: NoiseScheduleConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """USD3 noise schedule for discrete- or continuous-time diffusion.

    `num_steps == 0` follows the USD3 reference convention for continuous
    time, where `t_step` and `s_step` are already real-valued times in [0, 1].
    """

    cfg = config or NoiseScheduleConfig()
    t_step = t_step.float()
    s_step = torch.zeros_like(t_step) if s_step is None else s_step.float()
    if int(num_steps) < 0:
        raise ValueError(f"num_steps must be non-negative, got {num_steps}")

    if int(num_steps) == 0:
        if bool((t_step < 0).any()) or bool((t_step > 1.0).any()):
            raise ValueError("continuous t_step must be in [0, 1].")
        if bool((s_step < 0).any()) or bool((s_step > 1.0).any()):
            raise ValueError("continuous s_step must be in [0, 1].")
        t = t_step
        s = s_step
    else:
        if bool((t_step < 0).any()) or bool((t_step > num_steps).any()):
            raise ValueError("t_step must be in [0, num_steps].")
        if bool((s_step < 0).any()) or bool((s_step > num_steps).any()):
            raise ValueError("s_step must be in [0, num_steps].")
        t = t_step / float(num_steps)
        s = s_step / float(num_steps)
    schedule_type = cfg.schedule_type

    if schedule_type == "cosine":
        a = 0.008 if cfg.a is None else cfg.a

        def h(x: torch.Tensor) -> torch.Tensor:
            angle = (x + a) / (1.0 + a) * torch.pi * 0.5
            return torch.cos(angle)

        alphabar_t = h(t) / h(s)
        beta_t = torch.pi * torch.tan(
            (t + a) / (1.0 + a) * torch.pi * 0.5,
        )
        beta_t = beta_t / (2.0 * (1.0 + a))
    elif schedule_type == "exponential":
        a = 0.5 if cfg.a is None else cfg.a
        b = 10.0 if cfg.b is None else cfg.b
        b_power_t = torch.exp(t * math.log(b))
        b_power_s = torch.exp(s * math.log(b))
        alphabar_t = torch.exp(a * t * (b_power_s - b_power_t))
        beta_t = a * b_power_t * math.log(b)
    elif schedule_type == "linear":
        alphabar_t = 1.0 - t
        beta_t = 1.0 / (1.0 - t).clamp_min(cfg.min_alphabar)
    elif schedule_type == "constant":
        a = 0.03 if cfg.a is None else cfg.a
        alphabar_t = torch.exp(-a * (t - s))
        beta_t = torch.full_like(t, a)
    elif schedule_type == "geometric":
        sigma_min = torch.as_tensor(
            cfg.sigma_min,
            device=t.device,
            dtype=t.dtype,
        )
        sigma_max = torch.as_tensor(
            cfg.sigma_max,
            device=t.device,
            dtype=t.dtype,
        )
        sigma_t = sigma_min ** (1.0 - t) * sigma_max ** t
        sigma_s = sigma_min ** (1.0 - s) * sigma_max ** s
        beta_t = sigma_t * (sigma_max.log() - sigma_min.log())
        alphabar_t = torch.exp(-(sigma_t - sigma_s))
    elif schedule_type == "loglinear":
        beta_t = (1.0 - cfg.eps) / (1.0 - (1.0 - cfg.eps) * t)
        t_term = -torch.log1p(-(1.0 - cfg.eps) * t)
        s_term = -torch.log1p(-(1.0 - cfg.eps) * s)
        alphabar_t = torch.exp(-(t_term - s_term))
    else:
        raise ValueError(f"Unsupported schedule_type={schedule_type!r}")

    alphabar_t = torch.clip(
        alphabar_t,
        min=cfg.min_alphabar,
        max=1.0 - cfg.min_alphabar,
    )
    beta_t = torch.clip(beta_t, max=cfg.max_beta)
    return alphabar_t, beta_t


def discrete_noise_schedule(
    t_step: torch.Tensor,
    num_steps: int,
    s_step: torch.Tensor | None = None,
    config: NoiseScheduleConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible name for the unified USD3 noise schedule."""

    return noise_schedule(
        t_step=t_step,
        num_steps=num_steps,
        s_step=s_step,
        config=config,
    )
