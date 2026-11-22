from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalSlotEncoding(nn.Module):
    """Fixed slot positions regenerated from model config at runtime."""

    def __init__(self, d_model: int, max_len: int = 10):
        super().__init__()
        if d_model <= 0 or max_len <= 0:
            raise ValueError("d_model and max_len must be positive.")
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        angles = positions * frequencies
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(angles)
        encoding[:, 1::2] = torch.cos(angles[:, :d_model // 2])
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        set_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x.size(1) > self.encoding.size(0):
            raise ValueError(
                f"Slot count {x.size(1)} exceeds fixed PE capacity "
                f"{self.encoding.size(0)}."
            )
        positions = self.encoding[:x.size(1)].to(dtype=x.dtype)
        return x + positions.unsqueeze(0) * set_mask.unsqueeze(-1).to(x.dtype)
