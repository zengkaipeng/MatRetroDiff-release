from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from matretrodiff.data import MaterialTokenBatch
from matretrodiff.utils.tensor_dataclass import TensorDataclassMixin

from .formula_encoder import FormulaTransformerEncoder
from .numerical import FiLM, NumericalEmbedding
from .positional import SinusoidalSlotEncoding

ConditionMode = Literal["element", "whole", "mix"]


@dataclass
class EncodedMaterials(TensorDataclassMixin):
    material_embedding: torch.Tensor
    element_embedding: torch.Tensor
    element_mask: torch.Tensor


@dataclass
class DiffusionBackboneOutput(TensorDataclassMixin):
    updated_material_embedding: torch.Tensor
    set_mask: torch.Tensor
    target_material_embedding: torch.Tensor
    target_element_embedding: torch.Tensor
    target_element_mask: torch.Tensor
    extendable_scores: torch.Tensor
    time_condition: torch.Tensor | None = None
    precursor_anchor: torch.Tensor | None = None
    precursor_mask: torch.Tensor | None = None


class AdaLayerNorm(nn.Module):
    def __init__(self, d_model: int, cond_dim: int | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        cond_dim = d_model if cond_dim is None else int(cond_dim)
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, d_model * 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        gamma, beta = self.cond_proj(condition).chunk(2, dim=-1)
        while gamma.dim() < x.dim():
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return self.norm(x) * (1.0 + gamma) + beta


class ResidualRoleAdapter(nn.Module):
    """Post-LN residual role adapter for CLS material embeddings."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.adapter = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.adapter(x))


class MaterialSetBlock(nn.Module):
    """Self-attention over material slots plus optional target conditioning."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        condition_mode: ConditionMode,
        dropout: float = 0.1,
    ):
        super().__init__()
        if condition_mode not in {"element", "whole", "mix"}:
            raise ValueError(f"Unknown condition_mode={condition_mode!r}")
        self.condition_mode = condition_mode
        self.self_attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        if condition_mode == "whole":
            self.sa_adaln = AdaLayerNorm(d_model, cond_dim=d_model * 2)
            return

        self.sa_norm = AdaLayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        if condition_mode == "mix":
            self.ca_adaln = AdaLayerNorm(d_model, cond_dim=d_model * 2)
        else:
            self.ca_norm = AdaLayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        set_mask: torch.Tensor,
        target_material_embedding: torch.Tensor,
        target_element_embedding: torch.Tensor,
        target_element_mask: torch.Tensor,
        time_embedding: torch.Tensor,
    ) -> torch.Tensor:
        target_time = torch.cat(
            [target_material_embedding, time_embedding],
            dim=-1,
        )
        key_padding_mask = ~set_mask.bool()
        sa_out, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(sa_out)
        if self.condition_mode == "whole":
            x = self.sa_adaln(x, target_time)
            return x * set_mask.float().unsqueeze(-1)

        x = self.sa_norm(x, time_embedding)
        ca_out, _ = self.cross_attn(
            query=x,
            key=target_element_embedding,
            value=target_element_embedding,
            key_padding_mask=~target_element_mask.bool(),
            need_weights=False,
        )
        x = x + self.dropout(ca_out)
        if self.condition_mode == "mix":
            x = self.ca_adaln(x, target_time)
        else:
            x = self.ca_norm(x, time_embedding)
        return x * set_mask.float().unsqueeze(-1)


class MaterialDiffusionBackbone(nn.Module):
    """Backbone that updates a padded set of material embeddings.

    Inputs:
        material_set: MaterialTokenBatch with tensors shaped
            `(batch, set_size, max_elems)`.
        target: MaterialTokenBatch with tensors shaped `(batch, max_elems)`.
        set_mask: optional structural mask `(batch, set_size)` for truly
            absent set slots. Do not derive it from `index != 0`: the empty
            precursor class is a valid material slot and should participate in
            noisy-set self-attention.

    The shared FormulaTransformerEncoder returns a CLS material embedding and
    per-element embeddings. The set material embeddings are updated by
    self-attention blocks conditioned on the target material.
    """

    def __init__(
        self,
        formula_encoder: FormulaTransformerEncoder | None = None,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        condition_mode: ConditionMode = "element",
        dropout: float = 0.1,
        time_n_cls: int = 200,
        slot_positional_encoding: bool = False,
        max_slot_positions: int = 10,
    ):
        super().__init__()
        self.formula_encoder = formula_encoder or FormulaTransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.d_model = self.formula_encoder.d_model
        self.condition_mode = condition_mode
        self.slot_position_encoding = (
            SinusoidalSlotEncoding(self.d_model, max_slot_positions)
            if slot_positional_encoding
            else None
        )
        self.empty_material_embedding = nn.Parameter(torch.zeros(self.d_model))
        self.set_material_adapter = ResidualRoleAdapter(
            self.d_model,
            dropout=dropout,
        )
        self.target_material_adapter = ResidualRoleAdapter(
            self.d_model,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList([
            MaterialSetBlock(
                d_model=self.d_model,
                num_heads=num_heads,
                condition_mode=condition_mode,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.time_embedding = NumericalEmbedding(
            n_cls=int(time_n_cls),
            emb_dim=self.d_model,
        )
        self.time_film = FiLM(self.d_model)
        self.precursor_anchor = ResidualRoleAdapter(
            self.d_model,
            dropout=dropout,
        )
        self.extendable_pair_head = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )

    def _replace_masked_with_empty(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = mask.to(device=embeddings.device, dtype=torch.bool)
        if tuple(mask.shape) != tuple(embeddings.shape[:-1]):
            raise ValueError(
                "mask shape must match embedding leading dimensions: "
                f"{tuple(mask.shape)} != {tuple(embeddings.shape[:-1])}"
            )
        empty = self.empty_material_embedding.to(
            device=embeddings.device,
            dtype=embeddings.dtype,
        )
        empty = empty.view(*([1] * (embeddings.dim() - 1)), self.d_model)
        return torch.where(mask.unsqueeze(-1), embeddings, empty)

    @staticmethod
    def _flatten_material_batch(
        batch: MaterialTokenBatch,
    ) -> tuple[MaterialTokenBatch, tuple[int, ...]]:
        leading_shape = tuple(batch.fracs.shape[:-1])
        flat_shape = (-1, batch.fracs.shape[-1])
        flat = MaterialTokenBatch(
            atom_idx=batch.atom_idx.reshape(flat_shape),
            electronegativity=batch.electronegativity.reshape(flat_shape),
            atomic_radius=batch.atomic_radius.reshape(flat_shape),
            atomic_mass=batch.atomic_mass.reshape(flat_shape),
            group=batch.group.reshape(flat_shape),
            row=batch.row.reshape(flat_shape),
            valence=batch.valence.reshape(flat_shape),
            is_metal=batch.is_metal.reshape(flat_shape),
            is_transition_metal=batch.is_transition_metal.reshape(flat_shape),
            is_alkali=batch.is_alkali.reshape(flat_shape),
            is_alkaline=batch.is_alkaline.reshape(flat_shape),
            fracs=batch.fracs.reshape(flat_shape),
            mask=batch.mask.reshape(flat_shape),
        )
        return flat, leading_shape

    def encode_materials(self, batch: MaterialTokenBatch) -> EncodedMaterials:
        flat, leading_shape = self._flatten_material_batch(batch)
        encoded = self.formula_encoder(flat, return_tokens=True)
        material = encoded["embedding"].reshape(*leading_shape, self.d_model)
        tokens = encoded["tokens"]
        valid_mask = encoded["valid_mask"]
        max_elems = batch.fracs.shape[-1]
        if tokens.size(1) == max_elems + 1:
            tokens = tokens[:, 1:]
            valid_mask = valid_mask[:, 1:]
        elif tokens.size(1) != max_elems:
            raise ValueError(
                "formula_encoder returned an unexpected token count: "
                f"{tokens.size(1)} for max_elems={max_elems}"
            )
        element = tokens.reshape(*leading_shape, max_elems, self.d_model)
        element_mask = valid_mask.reshape(*leading_shape, max_elems)
        element = self._replace_masked_with_empty(element, element_mask)
        # A material with no valid element tokens is the explicit empty
        # material class. Replace only its CLS representation here; do not use
        # this mask as the set self-attention mask.
        material_mask = element_mask.any(dim=-1)
        material = self._replace_masked_with_empty(material, material_mask)
        return EncodedMaterials(
            material_embedding=material,
            element_embedding=element,
            element_mask=element_mask,
        )

    def encode_target_condition(
        self,
        target: MaterialTokenBatch,
    ) -> EncodedMaterials:
        target_encoded = self.encode_materials(target)
        if target_encoded.material_embedding.dim() != 2:
            raise ValueError(
                "target must have shape (batch, max_elems); "
                "got material embedding shape "
                f"{tuple(target_encoded.material_embedding.shape)}"
            )
        target_condition = self.target_material_adapter(
            target_encoded.material_embedding,
        )
        return EncodedMaterials(
            material_embedding=target_condition,
            element_embedding=target_encoded.element_embedding,
            element_mask=target_encoded.element_mask,
        )

    @staticmethod
    def _default_set_mask(updated: torch.Tensor) -> torch.Tensor:
        if updated.dim() != 3:
            raise ValueError(
                "material_set must have shape (batch, set_size, max_elems); "
                f"got material embedding shape {tuple(updated.shape)}"
            )
        return torch.ones(
            updated.shape[:2],
            dtype=torch.bool,
            device=updated.device,
        )

    def _time_condition(
        self,
        time_steps: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if time_steps is None:
            return None
        time_steps = time_steps.to(device=device, dtype=dtype)
        if time_steps.dim() == 0:
            time_steps = time_steps.expand(batch_size)
        if time_steps.shape != (batch_size,):
            raise ValueError(
                "time_steps must have shape (batch,), got "
                f"{tuple(time_steps.shape)} for batch={batch_size}"
            )
        return self.time_embedding(time_steps)

    def _extendable_scores(
        self,
        updated: torch.Tensor,
        set_mask: torch.Tensor,
        precursor_batch: MaterialTokenBatch,
        precursor_mask: torch.Tensor | None,
        cached_precursor_anchor: torch.Tensor | None = None,
        cached_precursor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if cached_precursor_anchor is None:
            precursor_encoded = self.encode_materials(precursor_batch)
            anchor = self.precursor_anchor(precursor_encoded.material_embedding)
        else:
            anchor = cached_precursor_anchor
            if cached_precursor_mask is not None:
                precursor_mask = cached_precursor_mask

        if anchor.dim() == 2:
            pair = torch.cat([
                updated.unsqueeze(2).expand(-1, -1, anchor.size(0), -1),
                anchor.unsqueeze(0).unsqueeze(0).expand(
                    updated.size(0),
                    updated.size(1),
                    -1,
                    -1,
                ),
            ], dim=-1)
            scores = self.extendable_pair_head(pair).squeeze(-1)
            if precursor_mask is None:
                precursor_mask = torch.ones(
                    anchor.size(0),
                    dtype=torch.bool,
                    device=updated.device,
                )
            else:
                precursor_mask = precursor_mask.to(
                    device=updated.device,
                    dtype=torch.bool,
                )
            score_mask = (
                set_mask.bool().unsqueeze(-1)
                & precursor_mask.bool().view(1, 1, -1)
            )
            return (
                scores.masked_fill(~score_mask, float("-inf")),
                anchor,
                precursor_mask,
            )

        if anchor.dim() != 3:
            raise ValueError(
                "precursor_batch must have shape (P, L) or (B, P, L)."
            )
        if anchor.size(0) != updated.size(0):
            raise ValueError(
                "Batched precursor library must share batch size with "
                "material_set: "
                f"{anchor.size(0)} != {updated.size(0)}"
            )
        pair = torch.cat([
            updated.unsqueeze(2).expand(-1, -1, anchor.size(1), -1),
            anchor.unsqueeze(1).expand(-1, updated.size(1), -1, -1),
        ], dim=-1)
        scores = self.extendable_pair_head(pair).squeeze(-1)
        if precursor_mask is None:
            precursor_mask = torch.ones(
                anchor.shape[:2],
                dtype=torch.bool,
                device=updated.device,
            )
        else:
            precursor_mask = precursor_mask.to(
                device=updated.device,
                dtype=torch.bool,
            )
        score_mask = (
            set_mask.bool().unsqueeze(-1)
            & precursor_mask.bool().unsqueeze(1)
        )
        return (
            scores.masked_fill(~score_mask, float("-inf")),
            anchor,
            precursor_mask,
        )

    def forward(
        self,
        material_set: MaterialTokenBatch | None,
        target: MaterialTokenBatch,
        precursor_batch: MaterialTokenBatch,
        set_mask: torch.Tensor | None = None,
        precursor_mask: torch.Tensor | None = None,
        time_steps: torch.Tensor | None = None,
        cached_target_condition: EncodedMaterials | None = None,
        cached_material_set_embedding: torch.Tensor | None = None,
        cached_precursor_anchor: torch.Tensor | None = None,
        cached_precursor_mask: torch.Tensor | None = None,
    ) -> DiffusionBackboneOutput:
        if cached_material_set_embedding is None:
            if material_set is None:
                raise ValueError(
                    "material_set is required when "
                    "cached_material_set_embedding is not provided."
                )
            set_encoded = self.encode_materials(material_set)
            material_embedding = set_encoded.material_embedding
        else:
            material_embedding = cached_material_set_embedding
        target_encoded = (
            self.encode_target_condition(target)
            if cached_target_condition is None
            else cached_target_condition
        )
        updated = self.set_material_adapter(material_embedding)
        if updated.dim() != 3:
            raise ValueError(
                "material_set must have shape (batch, set_size, max_elems); "
                f"got material embedding shape {tuple(updated.shape)}"
            )
        if set_mask is None:
            set_mask = self._default_set_mask(updated)
        else:
            set_mask = set_mask.to(device=updated.device, dtype=torch.bool)
            updated = self._replace_masked_with_empty(updated, set_mask)
        if target_encoded.material_embedding.dim() != 2:
            raise ValueError(
                "target must have shape (batch, max_elems); "
                "got material embedding shape "
                f"{tuple(target_encoded.material_embedding.shape)}"
            )
        if updated.size(0) != target_encoded.material_embedding.size(0):
            raise ValueError("material_set and target batch sizes must match.")

        target_condition = target_encoded.material_embedding
        time_condition = self._time_condition(
            time_steps=time_steps,
            batch_size=updated.size(0),
            device=updated.device,
            dtype=updated.dtype,
        )
        if time_condition is not None:
            # Time describes the noising level of the generated set. Use FiLM
            # to modulate the noised precursor slots while keeping target
            # chemistry encodings pure.
            updated = self.time_film(
                updated,
                time_condition.unsqueeze(1),
            )
            updated = self._replace_masked_with_empty(updated, set_mask)
        else:
            time_condition = torch.zeros_like(target_condition)

        if self.slot_position_encoding is not None:
            updated = self.slot_position_encoding(updated, set_mask)

        for block in self.blocks:
            updated = block(
                updated,
                set_mask,
                target_condition,
                target_encoded.element_embedding,
                target_encoded.element_mask,
                time_condition,
            )
            updated = self._replace_masked_with_empty(updated, set_mask)

        (
            extendable_scores,
            precursor_anchor,
            resolved_precursor_mask,
        ) = self._extendable_scores(
            updated,
            set_mask,
            precursor_batch,
            precursor_mask,
            cached_precursor_anchor,
            cached_precursor_mask,
        )

        return DiffusionBackboneOutput(
            updated_material_embedding=updated,
            set_mask=set_mask,
            target_material_embedding=target_condition,
            target_element_embedding=target_encoded.element_embedding,
            target_element_mask=target_encoded.element_mask,
            time_condition=time_condition,
            extendable_scores=extendable_scores,
            precursor_anchor=precursor_anchor,
            precursor_mask=resolved_precursor_mask,
        )
