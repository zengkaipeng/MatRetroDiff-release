from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Mapping

from torch import nn

from .diffusion_backbone import MaterialDiffusionBackbone
from .formula_encoder import FormulaTransformerEncoder

ModelConfig = Mapping[str, Any]


class ModelConfigError(ValueError):
    """Raised when a model JSON config is malformed."""


MODEL_TYPE_ALIASES = {
    "formula_encoder": "FormulaTransformerEncoder",
    "formula_transformer_encoder": "FormulaTransformerEncoder",
    "FormulaTransformerEncoder": "FormulaTransformerEncoder",
    "material_diffusion_backbone": "MaterialDiffusionBackbone",
    "diffusion_backbone": "MaterialDiffusionBackbone",
    "MaterialDiffusionBackbone": "MaterialDiffusionBackbone",
}


def load_model_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ModelConfigError(
            f"Model config must be a JSON object, got {type(config).__name__}."
        )
    return config


def build_model_from_json(path: str | Path) -> nn.Module:
    return build_model_from_config(load_model_config(path))


def build_model_from_config(config: ModelConfig) -> nn.Module:
    model_type = _model_type(config)
    if model_type == "FormulaTransformerEncoder":
        return FormulaTransformerEncoder(**_model_args(
            config,
            "args",
            FormulaTransformerEncoder,
        ))
    if model_type == "MaterialDiffusionBackbone":
        return _build_diffusion_backbone(config)
    raise ModelConfigError(f"Unsupported model_type={model_type!r}.")


def _build_diffusion_backbone(
    config: ModelConfig,
) -> MaterialDiffusionBackbone:
    backbone_args = _model_args(
        config,
        "args",
        MaterialDiffusionBackbone,
        exclude={"formula_encoder"},
    )
    if "backbone" in config:
        backbone_args = {
            **backbone_args,
            **_model_args(
                config,
                "backbone",
                MaterialDiffusionBackbone,
                exclude={"formula_encoder"},
            ),
        }

    formula_config = config.get("formula_encoder")
    if formula_config is None:
        return MaterialDiffusionBackbone(**backbone_args)
    if not isinstance(formula_config, Mapping):
        raise ModelConfigError("formula_encoder must be a JSON object.")

    formula_encoder = _build_formula_encoder_from_nested(formula_config)
    if "d_model" in backbone_args:
        backbone_d_model = int(backbone_args["d_model"])
        if backbone_d_model != formula_encoder.d_model:
            raise ModelConfigError(
                "backbone d_model must match formula_encoder d_model: "
                f"{backbone_d_model} != {formula_encoder.d_model}"
            )
    backbone_args.pop("d_model", None)
    return MaterialDiffusionBackbone(
        formula_encoder=formula_encoder,
        **backbone_args,
    )


def _build_formula_encoder_from_nested(
    config: ModelConfig,
) -> FormulaTransformerEncoder:
    model_type = _model_type(
        config,
        default="FormulaTransformerEncoder",
    )
    if model_type != "FormulaTransformerEncoder":
        raise ModelConfigError(
            "Nested formula_encoder must use model_type "
            "'FormulaTransformerEncoder'."
        )
    return FormulaTransformerEncoder(**_model_args(
        config,
        "args",
        FormulaTransformerEncoder,
    ))


def _model_type(
    config: ModelConfig,
    default: str | None = None,
) -> str:
    raw_type = (
        config.get("model_type")
        or config.get("type")
        or config.get("name")
        or default
    )
    if raw_type is None:
        raise ModelConfigError(
            "Model config requires a model_type field."
        )
    if not isinstance(raw_type, str):
        raise ModelConfigError("model_type must be a string.")
    try:
        return MODEL_TYPE_ALIASES[raw_type]
    except KeyError as exc:
        raise ModelConfigError(
            f"Unsupported model_type={raw_type!r}."
        ) from exc


def _model_args(
    config: ModelConfig,
    key: str,
    cls: type | None = None,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    raw_args = config.get(key, {})
    if raw_args is None:
        return {}
    if not isinstance(raw_args, Mapping):
        raise ModelConfigError(f"{key} must be a JSON object.")
    args = dict(raw_args)
    if key == "args":
        _reject_unknown_top_level_args(config, args)
    _validate_constructor_args(args)
    if cls is not None:
        _reject_unknown_constructor_args(args, cls, exclude)
    return args


def _reject_unknown_top_level_args(
    config: ModelConfig,
    args: dict[str, Any],
) -> None:
    for key, value in config.items():
        if key in {
            "model_type",
            "type",
            "name",
            "args",
            "backbone",
            "formula_encoder",
        }:
            continue
        args.setdefault(key, value)


def _validate_constructor_args(args: dict[str, Any]) -> None:
    unsupported = {
        "formula_encoder",
        "backbone",
        "model_type",
        "type",
        "name",
    } & set(args)
    if unsupported:
        names = ", ".join(sorted(unsupported))
        raise ModelConfigError(
            f"Unexpected constructor argument(s): {names}"
        )


def _reject_unknown_constructor_args(
    args: dict[str, Any],
    cls: type,
    exclude: set[str] | None = None,
) -> None:
    exclude = set() if exclude is None else set(exclude)
    params = inspect.signature(cls.__init__).parameters
    accepts_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params.values()
    )
    if accepts_kwargs:
        return
    allowed = {
        name
        for name in params
        if name != "self" and name not in exclude
    }
    unknown = set(args) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ModelConfigError(
            f"Unknown {cls.__name__} argument(s): {names}"
        )


def model_config_schema() -> dict[str, Any]:
    return {
        "FormulaTransformerEncoder": {
            "model_type": "formula_encoder",
            "args": _constructor_parameters(FormulaTransformerEncoder),
        },
        "MaterialDiffusionBackbone": {
            "model_type": "diffusion_backbone",
            "formula_encoder": {
                "args": _constructor_parameters(FormulaTransformerEncoder),
            },
            "args": _constructor_parameters(
                MaterialDiffusionBackbone,
                exclude={"formula_encoder"},
            ),
        },
    }


def _constructor_parameters(
    cls: type,
    exclude: set[str] | None = None,
) -> list[str]:
    exclude = set() if exclude is None else set(exclude)
    params = inspect.signature(cls.__init__).parameters
    return [
        name
        for name in params
        if name != "self" and name not in exclude
    ]
