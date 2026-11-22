from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from matretrodiff.features import TOKEN_FEATURES

from .element_features import ElementFeatureEmbedding
from .numerical import FiLM, NumericalEmbedding


class FormulaTransformerEncoder(nn.Module):
    """Transformer encoder for inorganic composition tokens.

    The model accepts tensorized formula tokens only. Formula-string parsing
    and feature extraction belong in dataset/data utilities.
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        frac_n_cls: int = 20,
        continuous_n_cls: Mapping[str, int] | None = None,
        default_continuous_n_cls: int = 100,
        use_self_attention: bool = True,
        noisy_numerical_training: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.use_self_attention = bool(use_self_attention)
        self.element_embedding = ElementFeatureEmbedding(
            emb_dim=self.d_model,
            continuous_n_cls=continuous_n_cls,
            default_n_cls=default_continuous_n_cls,
            noisy_numerical_training=noisy_numerical_training,
        )
        self.frac_embedding = NumericalEmbedding(
            n_cls=frac_n_cls,
            emb_dim=self.d_model,
            noisy_training=noisy_numerical_training,
        )
        self.frac_film = FiLM(self.d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(self.d_model)

    def embed_tokens(
        self,
        element_features: Mapping[str, torch.Tensor],
        fracs: torch.Tensor,
    ) -> torch.Tensor:
        element_emb = self.element_embedding(element_features)
        frac_emb = self.frac_embedding(fracs.float())
        return self.frac_film(element_emb, frac_emb)

    def _unpack_inputs(
        self,
        material_or_features,
        fracs: torch.Tensor | None,
        mask: torch.Tensor | None,
    ) -> tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        if fracs is not None or mask is not None:
            if fracs is None or mask is None:
                raise ValueError("fracs and mask must be provided together.")
            return material_or_features, fracs, mask

        if hasattr(material_or_features, "as_feature_dict"):
            return (
                material_or_features.as_feature_dict(),
                material_or_features.fracs,
                material_or_features.mask,
            )

        if all(hasattr(material_or_features, name) for name in TOKEN_FEATURES):
            features = {
                name: getattr(material_or_features, name)
                for name in TOKEN_FEATURES
            }
            return (
                features,
                material_or_features.fracs,
                material_or_features.mask,
            )

        raise TypeError(
            "Expected either (element_features, fracs, mask) or a "
            "material token batch with feature attributes, fracs, and mask."
        )

    def forward(
        self,
        material_or_features,
        fracs: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        return_tokens: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        element_features, fracs, mask = self._unpack_inputs(
            material_or_features,
            fracs,
            mask,
        )
        mask = mask.bool()
        token_emb = self.embed_tokens(element_features, fracs)
        token_emb = token_emb * mask.float().unsqueeze(-1)

        if not self.use_self_attention:
            weights = mask.float().unsqueeze(-1)
            pooled = (
                (token_emb * weights).sum(dim=1)
                / weights.sum(dim=1).clamp_min(1.0)
            )
            pooled = self.out_norm(pooled)
            if return_tokens:
                return {
                    "embedding": pooled,
                    "tokens": token_emb,
                    "valid_mask": mask,
                }
            return pooled

        cls = self.cls.expand(token_emb.size(0), -1, -1)
        h = torch.cat([cls, token_emb], dim=1)
        key_padding_mask = torch.cat([
            torch.zeros(h.size(0), 1, dtype=torch.bool, device=h.device),
            ~mask,
        ], dim=1)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        h = self.out_norm(h)
        embedding = h[:, 0]
        if return_tokens:
            valid_mask = torch.cat([
                torch.ones(h.size(0), 1, dtype=torch.bool, device=h.device),
                mask,
            ], dim=1)
            return {
                "embedding": embedding,
                "tokens": h,
                "valid_mask": valid_mask,
            }
        return embedding
