from __future__ import annotations

import json
from pathlib import Path

import torch


def sample_to_record(
    indices: torch.Tensor,
    formulas: list[str],
) -> dict[str, object]:
    values = [int(value) for value in indices.tolist()]
    return {
        "indices": values,
        "non_empty_indices": [value for value in values if value != 0],
        "non_empty_formulas": [
            formulas[value]
            for value in values
            if value != 0
        ],
    }


def load_sample_rows(
    samples_path: Path,
) -> tuple[list[list[int]], list[str], list[list[list[int]]]]:
    target_rows: list[list[int]] = []
    target_formulas: list[str] = []
    sample_rows: list[list[list[int]]] = []
    with samples_path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            record = json.loads(text)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_no}: expected JSON object.")
            ground_truth = record.get("ground_truth")
            if not isinstance(ground_truth, dict):
                raise ValueError(f"Line {line_no}: missing ground_truth.")
            target_indices = ground_truth.get("indices")
            if not isinstance(target_indices, list):
                raise ValueError(f"Line {line_no}: missing target indices.")
            samples = record.get("samples")
            if not isinstance(samples, list):
                raise ValueError(f"Line {line_no}: missing samples.")
            row_samples: list[list[int]] = []
            for sample_idx, sample in enumerate(samples, start=1):
                if not isinstance(sample, dict):
                    raise ValueError(
                        f"Line {line_no}, sample {sample_idx}: "
                        "expected JSON object."
                    )
                indices = sample.get("indices")
                if not isinstance(indices, list):
                    raise ValueError(
                        f"Line {line_no}, sample {sample_idx}: "
                        "missing indices."
                    )
                row_samples.append([int(value) for value in indices])
            target_rows.append([int(value) for value in target_indices])
            target_formulas.append(str(record.get("target_formula", "")))
            sample_rows.append(row_samples)
    if not target_rows:
        raise ValueError(f"No sample rows found in {samples_path}.")
    return target_rows, target_formulas, sample_rows
