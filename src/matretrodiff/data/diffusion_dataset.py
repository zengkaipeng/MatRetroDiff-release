from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from .formula_tokens import (
    EMPTY_MATERIAL_FORMULA,
    formula_to_token_batch,
    formula_to_tokens,
    stack_formula_token_batches,
)
from .material_batch import (
    MaterialTokenBatch,
    gather_materials_by_index,
)


class DiffusionSample(NamedTuple):
    target_formula: str
    target_index: int
    precursor_indices: torch.Tensor
    row_index: int

    def to(self, *args, **kwargs) -> "DiffusionSample":
        return DiffusionSample(
            target_formula=self.target_formula,
            target_index=self.target_index,
            precursor_indices=self.precursor_indices.to(*args, **kwargs),
            row_index=self.row_index,
        )


class DiffusionBatch(NamedTuple):
    target: MaterialTokenBatch
    precursor_indices: torch.Tensor
    row_indices: torch.Tensor
    precursor_library: MaterialTokenBatch | None = None
    precursor_library_mask: torch.Tensor | None = None
    target_formulas: tuple[str, ...] = ()
    empty_precursor_index: int = 0

    def to(self, *args, **kwargs) -> "DiffusionBatch":
        return DiffusionBatch(
            target=self.target.to(*args, **kwargs),
            precursor_indices=self.precursor_indices.to(*args, **kwargs),
            row_indices=self.row_indices.to(*args, **kwargs),
            precursor_library=self.precursor_library.to(*args, **kwargs)
            if self.precursor_library is not None else None,
            precursor_library_mask=self.precursor_library_mask.to(
                *args,
                **kwargs,
            )
            if self.precursor_library_mask is not None else None,
            target_formulas=self.target_formulas,
            empty_precursor_index=self.empty_precursor_index,
        )

    def material_set_from_indices(
        self,
        indices: torch.Tensor | None = None,
    ) -> MaterialTokenBatch:
        if self.precursor_library is None:
            raise RuntimeError(
                "precursor_library was not included in this batch."
            )
        return gather_materials_by_index(
            self.precursor_library,
            self.precursor_indices if indices is None else indices,
        )


def parse_precursor_ids(value) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [int(x) for x in parsed]
        return [int(parsed)]
    except Exception:
        return [int(x) for x in text.replace(";", ",").split(",") if x.strip()]


class MaterialDiffusionDataset(Dataset):
    """Clean dataset for diffusion training over precursor material sets.

    The dataset stores clean target formulas and clean precursor IDs. The
    collator tokenizes target formulas with dynamic padding. Timestep sampling
    and noising should be handled in the training step, then converted to
    material tokens with `batch.material_set_from_indices(noisy_indices)`.
    """

    def __init__(
        self,
        data_dir: str | Path,
        dataset: str | None = None,
        split_csv: str | Path | None = None,
        precursor_id_json: str | Path | None = None,
        split: str = "train",
        max_precursors: int = 8,
        max_elems: int | None = None,
        include_precursor_library: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.dataset = dataset
        self.split = split
        self.max_precursors = int(max_precursors)
        self.max_elems = int(max_elems) if max_elems is not None else None
        self.include_precursor_library = bool(include_precursor_library)
        self.empty_precursor_index = 0
        self.raw_precursor_index_offset = 1
        self.raw_to_model_index: dict[int, int] = {}
        self.precursor_mapping_info: dict[str, object] = {}

        split_path, id_path = self._resolve_input_paths(
            dataset=dataset,
            split_csv=split_csv,
            precursor_id_json=precursor_id_json,
        )

        df = pd.read_csv(split_path)
        self.df = (
            df[df["type"] == split]
            .reset_index(drop=False)
            .rename(columns={"index": "source_index"})
        )
        self.target_formulas = self.df["target"].astype(str).tolist()
        self.target_token_items = [
            formula_to_tokens(formula, max_elems=self.max_elems)
            for formula in self.target_formulas
        ]
        with id_path.open("r", encoding="utf-8") as f:
            raw_mapping = json.load(f)

        (
            self.precursor_formulas,
            self.raw_to_model_index,
            self.precursor_mapping_info,
        ) = self._build_precursor_mapping(
            raw_mapping,
        )
        if self.precursor_mapping_info.get("mode") == "swapped_empty":
            warnings.warn(
                "Empty precursor was not raw index 0; swapped raw empty "
                "with raw index 0 for model index 0. "
                f"info={self.precursor_mapping_info}",
                stacklevel=2,
            )
        self.precursor_library = formula_to_token_batch(
            self.precursor_formulas,
            max_elems=self.max_elems,
        ).to_torch()
        self.precursor_library_mask = torch.ones(
            len(self.precursor_formulas),
            dtype=torch.bool,
        )
        self.precursor_indices = self._build_precursor_index_tensors()

    def _resolve_input_paths(
        self,
        dataset: str | None,
        split_csv: str | Path | None,
        precursor_id_json: str | Path | None,
    ) -> tuple[Path, Path]:
        if (split_csv is None) != (precursor_id_json is None):
            raise ValueError(
                "Pass both split_csv and precursor_id_json, or neither."
            )
        if split_csv is not None and precursor_id_json is not None:
            split_path = Path(split_csv)
            id_path = Path(precursor_id_json)
        elif dataset is not None:
            split_path = self.data_dir / f"{dataset}_split.csv"
            id_path = self.data_dir / f"{dataset}_precursor_id.json"
        else:
            split_path, id_path = self._infer_input_paths()

        if not split_path.exists():
            raise FileNotFoundError(f"Missing split CSV: {split_path}")
        if not id_path.exists():
            raise FileNotFoundError(f"Missing precursor ID JSON: {id_path}")
        return split_path, id_path

    def _infer_input_paths(self) -> tuple[Path, Path]:
        pairs: list[tuple[Path, Path]] = []
        for split_path in sorted(self.data_dir.glob("*_split.csv")):
            prefix = split_path.name[:-len("_split.csv")]
            id_path = self.data_dir / f"{prefix}_precursor_id.json"
            if id_path.exists():
                pairs.append((split_path, id_path))
        if not pairs:
            raise FileNotFoundError(
                "Could not infer data files. Expected one *_split.csv and "
                "matching *_precursor_id.json in data_dir."
            )
        if len(pairs) > 1:
            names = ", ".join(path.name for path, _id_path in pairs)
            raise ValueError(
                "Found multiple dataset file pairs. Pass --dataset or "
                "--split-csv plus --precursor-id-json. Candidates: "
                f"{names}"
            )
        return pairs[0]

    @staticmethod
    def _raw_precursor_formula(raw_value: object) -> str:
        if isinstance(raw_value, (list, tuple)):
            if not raw_value:
                return EMPTY_MATERIAL_FORMULA
            return str(raw_value[0])
        return str(raw_value)

    @staticmethod
    def _is_empty_precursor_formula(formula: object) -> bool:
        if formula is None:
            return True
        text = str(formula).strip()
        return text in {"", EMPTY_MATERIAL_FORMULA}

    @classmethod
    def _build_precursor_mapping(
        cls,
        raw_mapping: dict[str, object],
    ) -> tuple[list[str], dict[int, int], dict[str, object]]:
        if not raw_mapping:
            return (
                [EMPTY_MATERIAL_FORMULA],
                {},
                {
                    "mode": "only_empty",
                    "empty_raw_index": None,
                    "swapped_with_raw_index": None,
                },
            )
        ids = sorted(int(pid) for pid in raw_mapping)
        if ids != list(range(max(ids) + 1)):
            missing = sorted(set(range(max(ids) + 1)) - set(ids))
            raise ValueError(
                "Precursor IDs must be contiguous from 0; "
                f"missing={missing[:10]}"
            )
        formulas_by_raw = {
            pid: cls._raw_precursor_formula(raw_mapping[str(pid)])
            for pid in ids
        }
        empty_ids = [
            pid
            for pid in ids
            if cls._is_empty_precursor_formula(formulas_by_raw[pid])
        ]
        if len(empty_ids) > 1:
            raise ValueError(
                "Precursor mapping contains multiple empty formulas: "
                f"{empty_ids}"
            )
        if not empty_ids:
            formulas = [EMPTY_MATERIAL_FORMULA] + [
                formulas_by_raw[pid]
                for pid in ids
            ]
            return (
                formulas,
                {pid: pid + 1 for pid in ids},
                {
                    "mode": "prepended_empty",
                    "empty_raw_index": None,
                    "swapped_with_raw_index": None,
                },
            )
        empty_id = empty_ids[0]
        if empty_id == 0:
            formulas = [
                EMPTY_MATERIAL_FORMULA
                if pid == 0 else formulas_by_raw[pid]
                for pid in ids
            ]
            return (
                formulas,
                {pid: pid for pid in ids},
                {
                    "mode": "empty_at_zero",
                    "empty_raw_index": 0,
                    "swapped_with_raw_index": None,
                },
            )

        formulas = [formulas_by_raw[pid] for pid in ids]
        formulas[0] = EMPTY_MATERIAL_FORMULA
        formulas[empty_id] = formulas_by_raw[0]
        raw_to_model = {pid: pid for pid in ids}
        raw_to_model[empty_id] = 0
        raw_to_model[0] = empty_id
        return (
            formulas,
            raw_to_model,
            {
                "mode": "swapped_empty",
                "empty_raw_index": empty_id,
                "swapped_with_raw_index": 0,
            },
        )

    @classmethod
    def _build_precursor_formula_list(
        cls,
        raw_mapping: dict[str, object],
    ) -> list[str]:
        formulas, _raw_to_model, _info = cls._build_precursor_mapping(
            raw_mapping,
        )
        return formulas

    def _build_precursor_index_tensors(self) -> torch.Tensor:
        indices = torch.full(
            (len(self.df), self.max_precursors),
            self.empty_precursor_index,
            dtype=torch.long,
        )
        for row_idx, value in enumerate(self.df["precursor_ids"].tolist()):
            pids = parse_precursor_ids(value)
            if len(pids) > self.max_precursors:
                raise ValueError(
                    f"Row {row_idx} has {len(pids)} precursors, "
                    f"larger than max_precursors={self.max_precursors}"
                )
            if pids:
                model_indices = [
                    self.raw_to_model_index.get(
                        pid,
                        pid + self.raw_precursor_index_offset,
                    )
                    for pid in pids
                ]
                if max(model_indices) >= len(self.precursor_formulas):
                    raise ValueError(
                        f"Row {row_idx} references precursor id {max(pids)}, "
                        "but the shifted library size is "
                        f"{len(self.precursor_formulas)}"
                    )
                indices[row_idx, :len(pids)] = torch.tensor(
                    model_indices,
                    dtype=torch.long,
                )
        return indices

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> DiffusionSample:
        return DiffusionSample(
            target_formula=self.target_formulas[idx],
            target_index=idx,
            precursor_indices=self.precursor_indices[idx],
            row_index=int(self.df.loc[idx, "source_index"]),
        )

    def collate_fn(self, samples: list[DiffusionSample]) -> DiffusionBatch:
        if not samples:
            raise ValueError("Cannot collate an empty sample list.")
        return DiffusionBatch(
            target=stack_formula_token_batches(
                [
                    self.target_token_items[sample.target_index]
                    for sample in samples
                ],
                max_elems=self.max_elems,
            ).to_torch(),
            precursor_indices=torch.stack(
                [sample.precursor_indices for sample in samples],
                dim=0,
            ),
            row_indices=torch.tensor(
                [sample.row_index for sample in samples],
                dtype=torch.long,
            ),
            precursor_library=(
                self.precursor_library
                if self.include_precursor_library
                else None
            ),
            precursor_library_mask=(
                self.precursor_library_mask
                if self.include_precursor_library
                else None
            ),
            target_formulas=tuple(sample.target_formula for sample in samples),
            empty_precursor_index=self.empty_precursor_index,
        )
