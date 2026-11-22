from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from matretrodiff.diffusion import PrecursorTable, save_marginal_json


def resolve_run_dir(output_dir: Path, log_name: str | None) -> Path:
    if log_name is None:
        return output_dir / str(time.time())
    log_path = Path(log_name)
    if log_path.is_absolute():
        raise ValueError("--log-name must be relative to --output-dir.")
    return output_dir / log_path


def load_training_history(
    path: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    if not path.exists():
        return [], [], []
    with path.open("r", encoding="utf-8") as f:
        log = json.load(f)
    return (
        list(log.get("train_loss_curve", [])),
        list(log.get("val_loss_curve", [])),
        list(log.get("val_performance_curve", [])),
    )


def save_training_log(
    path: Path,
    args: argparse.Namespace,
    run_dir: Path,
    train_curve: list[dict[str, Any]],
    val_loss_curve: list[dict[str, Any]],
    val_curve: list[dict[str, Any]],
    best_val_combo_1: float,
    best_val_score: float,
    best_val_metric: str,
    ema_config: dict[str, Any] | None,
    schedule_config: dict[str, Any],
) -> None:
    run_args = dict(vars(args))
    run_args["resolved_run_dir"] = run_dir.resolve()
    run_args["time_mode"] = (
        "continuous" if int(run_args.get("num_steps", 1000)) == 0
        else "discrete"
    )
    params_dir = (run_dir / "inference_reproduce_params").resolve()
    log = {
        "args": run_args,
        "inference_reproduce_params": {
            "dir": params_dir,
            "precursor_table": params_dir / "precursor_table.json",
            "marginal_json": params_dir / "marginal_distribution.json",
            "mapping_info": params_dir / "precursor_mapping_info.json",
        },
        "train_loss_curve": train_curve,
        "val_loss_curve": val_loss_curve,
        "val_performance_curve": val_curve,
        "best_val_combo_1": best_val_combo_1,
        "best_val_score": best_val_score,
        "best_val_metric": best_val_metric,
        "ema_config": ema_config,
        "schedule_config": schedule_config,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str)


def save_run_metadata(
    run_dir: Path,
    args: argparse.Namespace,
    model_config: dict[str, Any],
    precursor_formulas: list[str],
    marginal: torch.Tensor,
    mapping_info: dict[str, object],
    ema_config: dict[str, Any] | None,
    schedule_config: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    save_inference_reproduce_params(
        run_dir,
        precursor_formulas,
        marginal,
        mapping_info,
    )
    run_args = dict(vars(args))
    run_args["resolved_run_dir"] = run_dir.resolve()
    run_args["time_mode"] = (
        "continuous" if int(run_args.get("num_steps", 1000)) == 0
        else "discrete"
    )
    with (run_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(run_args, f, indent=2, default=str)
    with (run_dir / "model_config.json").open("w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)
    with (run_dir / "ema_config.json").open("w", encoding="utf-8") as f:
        json.dump(ema_config, f, indent=2)
    with (run_dir / "schedule_config.json").open("w", encoding="utf-8") as f:
        json.dump(schedule_config, f, indent=2)


def save_inference_reproduce_params(
    run_dir: Path,
    precursor_formulas: list[str],
    marginal: torch.Tensor,
    mapping_info: dict[str, object] | None = None,
) -> None:
    table = PrecursorTable.from_formulas(precursor_formulas)
    params_dir = run_dir / "inference_reproduce_params"
    params_dir.mkdir(parents=True, exist_ok=True)
    table.save_json(run_dir / "precursor_table.json")
    table.save_json(params_dir / "precursor_table.json")
    if mapping_info is not None:
        with (params_dir / "precursor_mapping_info.json").open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(mapping_info, f, indent=2, default=str)
    save_marginal_json(
        precursor_formulas,
        marginal,
        params_dir / "marginal_distribution.json",
    )
