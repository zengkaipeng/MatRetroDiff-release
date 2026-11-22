from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from matretrodiff.models import MaterialDiffusionBackbone
from matretrodiff.training.ema import EMAWrapper
from matretrodiff.training.train_state import warmup_state_payload

FULL_TRAINING_CHECKPOINT_KEYS = frozenset({
    "args",
    "best_val_combo_1",
    "best_val_metric",
    "best_val_score",
    "checkpoint_type",
    "ema_config",
    "epoch",
    "lr_scheduler_state",
    "model",
    "model_config",
    "optimizer",
    "schedule_config",
    "train_metrics",
    "val_metrics",
    "warmup_state",
})

TRAINING_METADATA_KEYS = frozenset({
    "args",
    "checkpoint_type",
    "ema_config",
    "ema_model",
    "ema_update_counts",
    "lr_scheduler_state",
    "optimizer",
    "train_metrics",
    "val_metrics",
    "warmup_state",
})


def is_empty_checkpoint_path(path: Path | str | None) -> bool:
    return path is None or str(path) == ""


def resolve_checkpoint_path(
    path: Path | str | None,
    resume_all: bool,
) -> Path | None:
    if is_empty_checkpoint_path(path):
        return None
    checkpoint_path = Path(path)
    if checkpoint_path.is_dir():
        if not resume_all:
            raise ValueError(
                "--checkpoint can only be a directory when --resume-all is "
                "set.",
            )
        checkpoint_path = checkpoint_path / "last.pt"
    return checkpoint_path


def load_full_training_checkpoint(
    path: Path,
    device: torch.device,
) -> dict[str, Any]:
    # Full training resumes are trusted local artifacts and may include
    # optimizer/scheduler state plus argparse values that are not guaranteed
    # to be compatible with weights_only=True.
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Full training checkpoint must be a dictionary.")
    missing = sorted(FULL_TRAINING_CHECKPOINT_KEYS - set(checkpoint))
    if missing:
        raise ValueError(
            "Checkpoint is not a full training checkpoint; "
            f"missing: {', '.join(missing)}.",
        )
    if checkpoint["checkpoint_type"] != "last":
        raise ValueError(
            "Full training checkpoint must have checkpoint_type='last', "
            f"got {checkpoint['checkpoint_type']!r}.",
        )
    if checkpoint["ema_config"] is not None:
        ema_missing = [
            key for key in ("ema_model", "ema_update_counts")
            if key not in checkpoint
        ]
        if ema_missing:
            raise ValueError(
                "EMA full checkpoint is missing: "
                + ", ".join(ema_missing),
            )
    return checkpoint


def load_model_weight_checkpoint(
    path: Path,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Model checkpoint must be a dictionary.")
    if any(key in checkpoint for key in TRAINING_METADATA_KEYS):
        raise ValueError(
            "Model-only loading expects a lightweight weight checkpoint. "
            "Use --resume-all for full last.pt checkpoints, or extract a "
            "weight checkpoint first.",
        )
    if "model" not in checkpoint:
        raise ValueError(
            "Lightweight model checkpoint must contain a 'model' state dict.",
        )
    state = checkpoint["model"]
    if not isinstance(state, dict):
        raise ValueError("Model checkpoint must contain a state dict.")
    return state


def load_inference_checkpoint(
    path: Path,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary.")
    if "model" not in checkpoint:
        raise ValueError("Checkpoint must contain a 'model' state dict.")
    present = sorted(TRAINING_METADATA_KEYS & set(checkpoint))
    if present:
        raise ValueError(
            "Inference checkpoint must be lightweight; found training/EMA "
            f"keys: {', '.join(present)}. Run "
            "scripts/extract_weight_from_last.py first.",
        )
    state = checkpoint["model"]
    if not isinstance(state, dict):
        raise ValueError("Checkpoint 'model' is not a state dict.")
    return checkpoint


def load_model_state_dict(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    allow_nonstrict_load: bool = False,
    label: str = "model",
) -> None:
    fixed_pe_key = "slot_position_encoding.encoding"
    if isinstance(model, MaterialDiffusionBackbone) and fixed_pe_key in state:
        state = state.copy()
        state.pop(fixed_pe_key)
        print(f"{label}_load=omit_fixed_slot_pe", flush=True)
    incompatible = model.load_state_dict(
        state,
        strict=not allow_nonstrict_load,
    )
    if not allow_nonstrict_load:
        return
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if not missing and not unexpected:
        print(f"{label}_load=strict_compatible", flush=True)
        return
    print(
        f"{label}_load=nonstrict "
        f"missing_keys={missing} unexpected_keys={unexpected}",
        flush=True,
    )


def model_state_dict_copy(
    model: MaterialDiffusionBackbone,
) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }


def inference_model_state_dict(
    model: MaterialDiffusionBackbone,
    ema: EMAWrapper | None,
) -> dict[str, torch.Tensor]:
    if ema is not None:
        return ema.as_state_dict()
    return model_state_dict_copy(model)


def weight_checkpoint_payload(
    model: MaterialDiffusionBackbone,
    ema: EMAWrapper | None,
) -> dict[str, dict[str, torch.Tensor]]:
    return {"model": inference_model_state_dict(model, ema)}


def full_checkpoint_payload(
    epoch: int,
    model: MaterialDiffusionBackbone,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any | None,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float] | None,
    args: argparse.Namespace,
    model_config: dict[str, Any],
    best_val_combo_1: float,
    best_val_score: float,
    best_val_metric: str,
    ema: EMAWrapper | None,
    ema_config: dict[str, Any] | None,
    schedule_config: dict[str, Any],
) -> dict[str, Any]:
    lr_scheduler_state = (
        lr_scheduler.state_dict()
        if lr_scheduler is not None
        else None
    )
    payload = {
        "checkpoint_type": "last",
        "epoch": epoch,
        "model": model_state_dict_copy(model),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler_state": lr_scheduler_state,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "best_val_combo_1": best_val_combo_1,
        "best_val_score": best_val_score,
        "best_val_metric": best_val_metric,
        "args": vars(args),
        "model_config": model_config,
        "ema_config": ema_config,
        "schedule_config": schedule_config,
        "warmup_state": warmup_state_payload(epoch, args, optimizer, ema),
    }
    if ema is not None:
        payload["ema_model"] = ema.as_state_dict()
        payload["ema_update_counts"] = ema.update_counts
    return payload


def restore_training_state(
    checkpoint: dict[str, Any],
    model: MaterialDiffusionBackbone,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any | None,
    ema: EMAWrapper | None,
) -> None:
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    lr_scheduler_state = checkpoint["lr_scheduler_state"]
    if lr_scheduler is not None and lr_scheduler_state is not None:
        lr_scheduler.load_state_dict(lr_scheduler_state)
    if ema is not None:
        if "ema_model" not in checkpoint:
            raise ValueError(
                "Resume checkpoint has EMA config but no ema_model.",
            )
        ema.from_state_dict(
            checkpoint["ema_model"],
            int(checkpoint["ema_update_counts"]),
        )
