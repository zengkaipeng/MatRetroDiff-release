from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from matretrodiff.features import (
    CONTINUOUS_FEATURES,
    INTEGER_FEATURES,
    TOKEN_FEATURES,
)

EMPTY_MATERIAL_FORMULA = "<EMPTY>"


@dataclass
class FormulaTokenBatch:
    element_features: dict[str, np.ndarray]
    fracs: np.ndarray
    mask: np.ndarray

    def to_torch(self, device=None) -> "MaterialTokenBatch":
        import torch

        from .material_batch import MaterialTokenBatch

        element_features = {
            name: torch.as_tensor(values, device=device)
            for name, values in self.element_features.items()
        }
        return MaterialTokenBatch.from_feature_dict(
            element_features=element_features,
            fracs=torch.as_tensor(
                self.fracs,
                dtype=torch.float32,
                device=device,
            ),
            mask=torch.as_tensor(self.mask, dtype=torch.bool, device=device),
        )


def _require_pymatgen():
    try:
        from pymatgen.core import Element
        from pymatgen.core.composition import Composition
    except Exception as exc:
        raise ImportError(
            "formula_to_tokens requires pymatgen. Install pymatgen in "
            "the data preprocessing environment, or pass precomputed "
            "tensors to the model."
        ) from exc
    return Element, Composition


def _element_feature_dict(element) -> dict[str, float | int]:
    try:
        valence = int(element.valence[1]) if element.valence is not None else 0
    except Exception:
        valence = 0
    return {
        "atom_idx": int(element.Z),
        "electronegativity": (
            float(element.X)
            if element.X is not None
            else 0.0
        ),
        "atomic_radius": (
            float(element.atomic_radius)
            if element.atomic_radius is not None
            else 0.0
        ),
        "atomic_mass": (
            float(element.atomic_mass)
            if element.atomic_mass is not None
            else 0.0
        ),
        "group": int(element.group) if element.group is not None else 0,
        "row": int(element.row) if element.row is not None else 0,
        "valence": valence,
        "is_metal": int(bool(element.is_metal)),
        "is_transition_metal": int(bool(element.is_transition_metal)),
        "is_alkali": int(bool(element.is_alkali)),
        "is_alkaline": int(bool(element.is_alkaline)),
    }


def _is_empty_formula(formula: object) -> bool:
    if formula is None:
        return True
    text = str(formula).strip()
    return text in {"", EMPTY_MATERIAL_FORMULA}


def empty_formula_tokens(max_elems: int = 1) -> FormulaTokenBatch:
    if max_elems <= 0:
        raise ValueError(f"max_elems must be positive, got {max_elems}")
    features: dict[str, np.ndarray] = {}
    for name in INTEGER_FEATURES:
        features[name] = np.zeros(max_elems, dtype=np.int64)
    for name in CONTINUOUS_FEATURES:
        features[name] = np.zeros(max_elems, dtype=np.float32)
    return FormulaTokenBatch(
        element_features=features,
        fracs=np.zeros(max_elems, dtype=np.float32),
        mask=np.zeros(max_elems, dtype=bool),
    )


def count_formula_elements(formula: object) -> int:
    """Return the number of distinct element tokens needed for a formula."""

    if _is_empty_formula(formula):
        return 0
    _element_cls, composition_cls = _require_pymatgen()
    comp = composition_cls(str(formula))
    return len(comp)


def formula_to_tokens(
    formula: str,
    max_elems: int | None = None,
) -> FormulaTokenBatch:
    """Convert one formula string to model-ready numpy arrays.

    The neural encoder should not call this function during forward passes.
    Use it in datasets, collators, or preprocessing scripts.
    """

    if max_elems is not None and int(max_elems) <= 0:
        raise ValueError(f"max_elems must be positive, got {max_elems}")

    if _is_empty_formula(formula):
        return empty_formula_tokens(
            max_elems=1 if max_elems is None else max_elems,
        )

    _element_cls, composition_cls = _require_pymatgen()
    comp = composition_cls(str(formula))
    max_elems = max(1, len(comp)) if max_elems is None else int(max_elems)
    total = float(sum(comp.values()))
    rows = []
    for element, amount in comp.items():
        frac = float(amount) / total if total > 0 else 0.0
        rows.append((element.Z, frac, _element_feature_dict(element)))
    rows.sort(key=lambda item: (-item[1], item[0]))
    rows = rows[:max_elems]

    features: dict[str, np.ndarray] = {}
    for name in INTEGER_FEATURES:
        features[name] = np.zeros(max_elems, dtype=np.int64)
    for name in CONTINUOUS_FEATURES:
        features[name] = np.zeros(max_elems, dtype=np.float32)
    fracs = np.zeros(max_elems, dtype=np.float32)
    mask = np.zeros(max_elems, dtype=bool)

    for idx, (_z, frac, feat_dict) in enumerate(rows):
        fracs[idx] = frac
        mask[idx] = True
        for name in TOKEN_FEATURES:
            features[name][idx] = feat_dict[name]

    return FormulaTokenBatch(element_features=features, fracs=fracs, mask=mask)


def _resolve_stack_max_elems(
    items: list[FormulaTokenBatch],
    max_elems: int | None,
) -> int:
    if max_elems is not None:
        max_elems = int(max_elems)
        if max_elems <= 0:
            raise ValueError(f"max_elems must be positive, got {max_elems}")
        return max_elems
    if not items:
        return 1
    return max(1, max(int(item.fracs.shape[-1]) for item in items))


def stack_formula_token_batches(
    items: list[FormulaTokenBatch],
    max_elems: int | None = None,
) -> FormulaTokenBatch:
    max_elems = _resolve_stack_max_elems(items, max_elems)
    if not items:
        empty_features = {
            name: np.zeros((0, max_elems), dtype=np.int64)
            for name in INTEGER_FEATURES
        }
        empty_features.update({
            name: np.zeros((0, max_elems), dtype=np.float32)
            for name in CONTINUOUS_FEATURES
        })
        return FormulaTokenBatch(
            element_features=empty_features,
            fracs=np.zeros((0, max_elems), dtype=np.float32),
            mask=np.zeros((0, max_elems), dtype=bool),
        )

    features: dict[str, np.ndarray] = {}
    for name in INTEGER_FEATURES:
        features[name] = np.zeros((len(items), max_elems), dtype=np.int64)
    for name in CONTINUOUS_FEATURES:
        features[name] = np.zeros((len(items), max_elems), dtype=np.float32)
    fracs = np.zeros((len(items), max_elems), dtype=np.float32)
    mask = np.zeros((len(items), max_elems), dtype=bool)

    for row_idx, item in enumerate(items):
        width = min(max_elems, int(item.fracs.shape[-1]))
        fracs[row_idx, :width] = item.fracs[:width]
        mask[row_idx, :width] = item.mask[:width]
        for name in TOKEN_FEATURES:
            features[name][row_idx, :width] = item.element_features[name][
                :width
            ]
    return FormulaTokenBatch(element_features=features, fracs=fracs, mask=mask)


def formula_to_token_batch(
    formulas: Iterable[str],
    max_elems: int | None = None,
) -> FormulaTokenBatch:
    formulas = list(formulas)
    items = [
        formula_to_tokens(formula, max_elems=max_elems)
        for formula in formulas
    ]
    return stack_formula_token_batches(items, max_elems=max_elems)


def validate_token_feature_ranges(features: Mapping[str, np.ndarray]) -> None:
    checks = {
        "atom_idx": (0, 118),
        "group": (0, 18),
        "row": (0, 9),
        "valence": (0, 16),
        "is_metal": (0, 1),
        "is_transition_metal": (0, 1),
        "is_alkali": (0, 1),
        "is_alkaline": (0, 1),
    }
    for name, (lo, hi) in checks.items():
        arr = np.asarray(features[name])
        if arr.size == 0:
            continue
        if int(arr.min()) < lo or int(arr.max()) > hi:
            raise ValueError(
                f"{name} values must be in [{lo}, {hi}], got "
                f"[{arr.min()}, {arr.max()}]"
            )
