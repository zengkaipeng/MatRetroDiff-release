from __future__ import annotations

import random
from pathlib import Path

import torch

from matretrodiff.diffusion import load_marginal_json, uniform_marginal


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(raw_device: str | None) -> torch.device:
    if raw_device is not None:
        return torch.device(raw_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_marginal(
    formulas: list[str],
    path: Path | None,
    device: torch.device,
) -> torch.Tensor:
    if path is None:
        return uniform_marginal(len(formulas), device=device)
    return load_marginal_json(formulas, path, device=device)
