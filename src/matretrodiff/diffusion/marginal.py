from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch

from matretrodiff.data import EMPTY_MATERIAL_FORMULA


@dataclass(frozen=True)
class PrecursorTable:
    """Stable index-to-formula mapping used by diffusion and inference."""

    formulas: tuple[str, ...]
    empty_index: int = 0

    def __post_init__(self) -> None:
        if not self.formulas:
            raise ValueError("PrecursorTable requires at least one formula.")
        if self.formulas[self.empty_index] != EMPTY_MATERIAL_FORMULA:
            raise ValueError(
                "PrecursorTable index 0 must be the empty material formula."
            )

    @classmethod
    def from_formulas(cls, formulas: Iterable[str]) -> "PrecursorTable":
        values = tuple(str(formula) for formula in formulas)
        return cls(formulas=values)

    @property
    def num_classes(self) -> int:
        return len(self.formulas)

    @property
    def formula_to_index(self) -> dict[str, int]:
        return {formula: idx for idx, formula in enumerate(self.formulas)}

    def to_json_dict(self) -> dict[str, object]:
        return {
            "empty_formula": EMPTY_MATERIAL_FORMULA,
            "empty_index": self.empty_index,
            "index_to_formula": {
                str(idx): formula
                for idx, formula in enumerate(self.formulas)
            },
        }

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_json_dict(), f, indent=2, sort_keys=True)

    @classmethod
    def load_json(cls, path: str | Path) -> "PrecursorTable":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        mapping = raw.get("index_to_formula")
        if not isinstance(mapping, Mapping):
            raise ValueError("Precursor table JSON needs index_to_formula.")
        ids = sorted(int(idx) for idx in mapping)
        if ids != list(range(len(ids))):
            raise ValueError("Precursor table indices must be contiguous.")
        return cls(tuple(str(mapping[str(idx)]) for idx in ids))


def uniform_marginal(
    num_classes: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    return torch.full(
        (num_classes,),
        1.0 / num_classes,
        device=device,
        dtype=dtype,
    )


def marginal_from_formula_probs(
    precursor_formulas: Iterable[str],
    formula_probs: Mapping[str, float],
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build and normalize a marginal from formula probability weights.

    Missing formulas receive probability zero. This lets a custom JSON focus
    probability mass on a subset while keeping the class table unchanged.
    """

    table = PrecursorTable.from_formulas(precursor_formulas)
    index = table.formula_to_index
    unknown = sorted(set(formula_probs) - set(index))
    if unknown:
        raise ValueError(
            "Custom marginal has formulas not present in the table: "
            f"{unknown[:5]}"
        )

    values = torch.zeros(table.num_classes, device=device, dtype=dtype)
    for formula, prob in formula_probs.items():
        prob = float(prob)
        if prob < 0:
            raise ValueError(f"Negative marginal probability for {formula}.")
        values[index[formula]] = prob
    total = values.sum()
    if float(total.detach().cpu()) <= 0.0:
        raise ValueError("Custom marginal probabilities sum to zero.")
    return values / total


def load_marginal_json(
    precursor_formulas: Iterable[str],
    path: str | Path,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, Mapping):
        raise ValueError("Custom marginal JSON must be an object.")
    return marginal_from_formula_probs(
        precursor_formulas=precursor_formulas,
        formula_probs={str(key): float(value) for key, value in raw.items()},
        device=device,
        dtype=dtype,
    )


def marginal_to_formula_probs(
    precursor_formulas: Iterable[str],
    marginal: torch.Tensor,
) -> dict[str, float]:
    formulas = [str(formula) for formula in precursor_formulas]
    values = marginal.detach().cpu().float().tolist()
    if len(formulas) != len(values):
        raise ValueError(
            "Marginal length must match precursor formulas: "
            f"{len(values)} != {len(formulas)}"
        )
    return {
        formula: float(values[idx])
        for idx, formula in enumerate(formulas)
    }


def save_marginal_json(
    precursor_formulas: Iterable[str],
    marginal: torch.Tensor,
    path: str | Path,
) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            marginal_to_formula_probs(precursor_formulas, marginal),
            f,
            indent=2,
            sort_keys=True,
        )
