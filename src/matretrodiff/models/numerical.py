from __future__ import annotations

import torch
from torch import nn


class NumericalEmbedding(nn.Module):
    """RAlign-style scalar embedding: Linear -> Softmax -> Linear.

    The first linear layer maps a raw scalar into `n_cls` basis logits.
    Softmax normalizes those basis weights, so upstream scalar values do not
    need hand normalization.
    """

    def __init__(self, n_cls: int, emb_dim: int, noisy_training: bool = False):
        super().__init__()
        if n_cls <= 0:
            raise ValueError(f"n_cls must be positive, got {n_cls}")
        self.n_cls = int(n_cls)
        self.emb_dim = int(emb_dim)
        self.noisy_training = bool(noisy_training)
        self.net = nn.Sequential(
            nn.Linear(1, self.n_cls),
            nn.Softmax(dim=-1),
            nn.Linear(self.n_cls, self.emb_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        out = self.net(values.float().unsqueeze(-1))
        if self.training and self.noisy_training:
            out = out + torch.randn_like(out)
        return out


class FiLM(nn.Module):
    """Feature-wise linear modulation from a condition embedding."""

    def __init__(self, emb_dim: int, cond_dim: int | None = None):
        super().__init__()
        cond_dim = emb_dim if cond_dim is None else cond_dim
        self.to_scale_shift = nn.Linear(cond_dim, emb_dim * 2)

    def forward(
        self,
        features: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        gamma, beta = self.to_scale_shift(condition).chunk(2, dim=-1)
        return features * (1.0 + gamma) + beta
