from __future__ import annotations

from typing import Mapping, NamedTuple

import torch


class MaterialTokenBatch(NamedTuple):
    """Tensor container for formula/material tokens.

    The encoder consumes this object directly, while training code can still
    access individual fields such as `batch.atom_idx` or move all tensors with
    `batch.to(device)`.
    """

    atom_idx: torch.Tensor
    electronegativity: torch.Tensor
    atomic_radius: torch.Tensor
    atomic_mass: torch.Tensor
    group: torch.Tensor
    row: torch.Tensor
    valence: torch.Tensor
    is_metal: torch.Tensor
    is_transition_metal: torch.Tensor
    is_alkali: torch.Tensor
    is_alkaline: torch.Tensor
    fracs: torch.Tensor
    mask: torch.Tensor

    @property
    def element_features(self) -> dict[str, torch.Tensor]:
        return self.as_feature_dict()

    def as_feature_dict(self) -> dict[str, torch.Tensor]:
        return {
            "atom_idx": self.atom_idx,
            "electronegativity": self.electronegativity,
            "atomic_radius": self.atomic_radius,
            "atomic_mass": self.atomic_mass,
            "group": self.group,
            "row": self.row,
            "valence": self.valence,
            "is_metal": self.is_metal,
            "is_transition_metal": self.is_transition_metal,
            "is_alkali": self.is_alkali,
            "is_alkaline": self.is_alkaline,
        }

    def to(self, *args, **kwargs) -> "MaterialTokenBatch":
        return MaterialTokenBatch(*(
            tensor.to(*args, **kwargs)
            for tensor in self
        ))

    def index_select(
        self,
        dim: int,
        index: torch.Tensor,
    ) -> "MaterialTokenBatch":
        return MaterialTokenBatch(*(
            tensor.index_select(dim, index)
            for tensor in self
        ))

    @classmethod
    def from_feature_dict(
        cls,
        element_features: Mapping[str, torch.Tensor],
        fracs: torch.Tensor,
        mask: torch.Tensor,
    ) -> "MaterialTokenBatch":
        return cls(
            atom_idx=element_features["atom_idx"],
            electronegativity=element_features["electronegativity"],
            atomic_radius=element_features["atomic_radius"],
            atomic_mass=element_features["atomic_mass"],
            group=element_features["group"],
            row=element_features["row"],
            valence=element_features["valence"],
            is_metal=element_features["is_metal"],
            is_transition_metal=element_features["is_transition_metal"],
            is_alkali=element_features["is_alkali"],
            is_alkaline=element_features["is_alkaline"],
            fracs=fracs,
            mask=mask,
        )


def stack_material_batches(
    batches: list[MaterialTokenBatch],
    dim: int = 0,
) -> MaterialTokenBatch:
    if not batches:
        raise ValueError("Cannot stack an empty material batch list.")
    return MaterialTokenBatch(*(
        torch.stack(
            [getattr(batch, field) for batch in batches],
            dim=dim,
        )
        for field in MaterialTokenBatch._fields
    ))


def slice_material_batch(
    batch: MaterialTokenBatch,
    index,
) -> MaterialTokenBatch:
    return MaterialTokenBatch(*(tensor[index] for tensor in batch))


def gather_materials_by_index(
    material_library: MaterialTokenBatch,
    indices: torch.Tensor,
    pad_index: int = 0,
) -> MaterialTokenBatch:
    """Gather material tokens by integer IDs, preserving index tensor shape.

    `indices` can be shaped `(set_size,)`, `(batch, set_size)`, or any leading
    shape. Index `0` is the explicit empty material by default. Positions equal
    to `pad_index` are gathered from row 0, so callers can still pass a custom
    pad sentinel such as `-1` while preserving the active `0 == empty`
    precursor convention.
    """

    if material_library.fracs.dim() != 2:
        raise ValueError(
            "material_library must be shaped (num_materials, max_elems); "
            f"got fracs shape {tuple(material_library.fracs.shape)}"
    )
    indices = indices.to(
        device=material_library.fracs.device,
        dtype=torch.long,
    )
    gather_indices = torch.where(
        indices == pad_index,
        torch.zeros_like(indices),
        indices,
    )
    if gather_indices.min().item() < 0:
        raise ValueError(f"indices must be >= 0 or pad_index={pad_index}")
    max_index = gather_indices.max().item()
    if max_index >= material_library.fracs.size(0):
        raw_max_index = indices.max().item()
        raise ValueError(
            f"indices contain material id {raw_max_index}, "
            f"but library size is {material_library.fracs.size(0)}"
        )

    gathered = []
    flat = gather_indices.reshape(-1)
    out_shape = (*indices.shape, material_library.fracs.shape[-1])
    for tensor in material_library:
        gathered.append(tensor.index_select(0, flat).reshape(out_shape))
    return MaterialTokenBatch(*gathered)
