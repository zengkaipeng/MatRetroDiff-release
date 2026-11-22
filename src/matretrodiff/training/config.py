from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from matretrodiff.diffusion import (
    NoiseScheduleConfig,
    load_noise_schedule_config,
    noise_schedule_config_to_dict,
)
from matretrodiff.models import load_model_config


def load_ema_config(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("--ema-config must contain a JSON object.")
    return config


_PATH_ARG_NAMES = frozenset({
    "data_dir",
    "split_csv",
    "precursor_id_json",
    "model_config",
    "output_dir",
    "schedule_config",
    "marginal_json",
    "ema_config",
    "checkpoint",
})


def _coerce_arg_value(name: str, value: Any) -> Any:
    if name in _PATH_ARG_NAMES and value is not None:
        if name == "checkpoint" and str(value) == "":
            return Path("")
        return Path(value)
    return value


def args_from_full_checkpoint(
    cli_args: argparse.Namespace,
    checkpoint: dict[str, Any],
) -> argparse.Namespace:
    checkpoint_args = checkpoint["args"]
    if not isinstance(checkpoint_args, dict):
        raise ValueError("Full checkpoint must contain args as a dict.")

    merged = dict(vars(cli_args))
    for name, value in checkpoint_args.items():
        merged[name] = _coerce_arg_value(name, value)

    merged["checkpoint"] = cli_args.checkpoint
    merged["resume_all"] = cli_args.resume_all
    merged["device"] = cli_args.device
    merged["scilence"] = cli_args.scilence
    return argparse.Namespace(**merged)


def validate_training_args(
    args: argparse.Namespace,
    full_checkpoint: dict[str, Any] | None,
) -> None:
    if full_checkpoint is not None:
        return
    required = {
        "--model-config": args.model_config,
        "--output-dir": args.output_dir,
        "--schedule-config": args.schedule_config,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "Fresh training runs require "
            + ", ".join(missing)
            + ".",
        )


def schedule_config_from_dict(
    config: dict[str, Any],
) -> NoiseScheduleConfig:
    return NoiseScheduleConfig(**config)


def resolve_training_configs(
    args: argparse.Namespace,
    full_checkpoint: dict[str, Any] | None,
) -> tuple[
    dict[str, Any],
    dict[str, Any] | None,
    NoiseScheduleConfig,
    dict[str, Any],
]:
    if full_checkpoint is None:
        ema_config = load_ema_config(args.ema_config)
        schedule_config = load_noise_schedule_config(args.schedule_config)
        return (
            load_model_config(args.model_config),
            ema_config,
            schedule_config,
            noise_schedule_config_to_dict(schedule_config),
        )

    model_config = full_checkpoint["model_config"]
    if not isinstance(model_config, dict):
        raise ValueError("Full checkpoint model_config must be a dict.")
    ema_config = full_checkpoint["ema_config"]
    if ema_config is not None and not isinstance(ema_config, dict):
        raise ValueError("Full checkpoint ema_config must be a dict or None.")
    schedule_config_dict = full_checkpoint["schedule_config"]
    if not isinstance(schedule_config_dict, dict):
        raise ValueError("Full checkpoint schedule_config must be a dict.")
    return (
        model_config,
        ema_config,
        schedule_config_from_dict(schedule_config_dict),
        schedule_config_dict,
    )
