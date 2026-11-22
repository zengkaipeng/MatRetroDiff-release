from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import torch


def move_tensor_tree(value: Any, *args, **kwargs):
    """Move tensors inside lightweight result containers."""

    if isinstance(value, torch.Tensor):
        return value.to(*args, **kwargs)
    if hasattr(value, "to") and callable(value.to):
        return value.to(*args, **kwargs)
    if isinstance(value, tuple):
        return type(value)(
            move_tensor_tree(item, *args, **kwargs)
            for item in value
        )
    if isinstance(value, list):
        return [move_tensor_tree(item, *args, **kwargs) for item in value]
    if isinstance(value, dict):
        return {
            key: move_tensor_tree(item, *args, **kwargs)
            for key, item in value.items()
        }
    return value


class TensorDataclassMixin:
    """Mixin that gives tensor-valued dataclass outputs `.to(...)`."""

    def to(self, *args, **kwargs):
        moved = {
            field.name: move_tensor_tree(
                getattr(self, field.name),
                *args,
                **kwargs,
            )
            for field in fields(self)
        }
        return replace(self, **moved)
