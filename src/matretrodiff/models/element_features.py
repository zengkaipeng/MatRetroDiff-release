from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn

from matretrodiff.features import (
    CONTINUOUS_FEATURES,
    INTEGER_FEATURES,
    TOKEN_FEATURES,
)

from .numerical import NumericalEmbedding


@dataclass(frozen=True)
class IntegerFeatureSpec:
    num_embeddings: int
    padding_idx: int | None = None


INTEGER_FEATURE_SPECS: dict[str, IntegerFeatureSpec] = {
    # 0 is padding/missing; real elements use atomic numbers 1..118.
    "atom_idx": IntegerFeatureSpec(119, padding_idx=0),
    # Pymatgen group is 1..18; 0 is missing/padding.
    "group": IntegerFeatureSpec(19, padding_idx=0),
    # Pymatgen row/period is small; keep room for rare/unknown rows.
    "row": IntegerFeatureSpec(10, padding_idx=0),
    # Legacy code used non-negative valence values. Keep bounded room.
    "valence": IntegerFeatureSpec(17, padding_idx=0),
    "is_metal": IntegerFeatureSpec(2),
    "is_transition_metal": IntegerFeatureSpec(2),
    "is_alkali": IntegerFeatureSpec(2),
    "is_alkaline": IntegerFeatureSpec(2),
}


DEFAULT_CONTINUOUS_N_CLS = {
    "electronegativity": 30,
    "atomic_radius": 30,
    "atomic_mass": 50,
}


class ElementFeatureEmbedding(nn.Module):
    """Embed 11 raw element properties and sum them into one token feature.

    Integer/bool properties use lookup embeddings. Continuous properties use
    RAlign-style numerical embeddings.
    """

    def __init__(
        self,
        emb_dim: int,
        continuous_n_cls: Mapping[str, int] | None = None,
        default_n_cls: int = 100,
        noisy_numerical_training: bool = False,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        n_cls_by_name = dict(DEFAULT_CONTINUOUS_N_CLS)
        if continuous_n_cls:
            n_cls_by_name.update({
                str(k): int(v)
                for k, v in continuous_n_cls.items()
            })

        self.integer_embeddings = nn.ModuleDict({
            name: nn.Embedding(
                spec.num_embeddings,
                self.emb_dim,
                padding_idx=spec.padding_idx,
            )
            for name, spec in INTEGER_FEATURE_SPECS.items()
        })
        self.continuous_embeddings = nn.ModuleDict({
            name: NumericalEmbedding(
                n_cls=n_cls_by_name.get(name, default_n_cls),
                emb_dim=self.emb_dim,
                noisy_training=noisy_numerical_training,
            )
            for name in CONTINUOUS_FEATURES
        })

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        missing = [name for name in TOKEN_FEATURES if name not in features]
        if missing:
            raise KeyError(f"Missing element feature tensors: {missing}")

        out = None
        for name, emb in self.integer_embeddings.items():
            values = features[name].long()
            min_value = (
                int(values.min().detach().cpu())
                if values.numel()
                else 0
            )
            max_value = (
                int(values.max().detach().cpu())
                if values.numel()
                else 0
            )
            max_index = emb.num_embeddings - 1
            if min_value < 0 or max_value > max_index:
                raise ValueError(
                    f"{name} must be in [0, {max_index}], got "
                    f"[{min_value}, {max_value}]"
                )
            part = emb(values)
            out = part if out is None else out + part

        for name, emb in self.continuous_embeddings.items():
            values = features[name].float()
            part = emb(values)
            out = part if out is None else out + part

        if out is None:
            raise RuntimeError("No element features were embedded.")
        return out
