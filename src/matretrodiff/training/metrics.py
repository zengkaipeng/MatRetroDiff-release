from __future__ import annotations

from enum import Enum

import torch
import torch.distributed as dist


class Summary(Enum):
    NONE = 0
    SUM = 1
    AVERAGE = 2
    COUNT = 3


class MetricCollector:
    def __init__(
        self,
        name: str,
        type_fmt: str = ":.6f",
        summary_type: Summary = Summary.AVERAGE,
    ):
        self.name = name
        self.type_fmt = type_fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.cnt = 0.0
        self.avg = 0.0

    def update(self, val: float, num: float = 1.0) -> None:
        self.val = float(val)
        self.sum += float(val)
        self.cnt += float(num)
        self.avg = self.sum / max(self.cnt, 1.0)

    def all_reduce(self, device: torch.device) -> None:
        if not dist.is_available() or not dist.is_initialized():
            return
        infos = torch.tensor(
            [self.sum, self.cnt],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(infos, op=dist.ReduceOp.SUM)
        self.sum, self.cnt = (float(value) for value in infos.tolist())
        self.avg = self.sum / max(self.cnt, 1.0)

    def get_value(self) -> float:
        if self.summary_type is Summary.AVERAGE:
            return self.avg
        if self.summary_type is Summary.SUM:
            return self.sum
        if self.summary_type is Summary.COUNT:
            return self.cnt
        raise ValueError(
            f"Metric {self.name!r} has no scalar value for Summary.NONE.",
        )

    def summary(self) -> str:
        if self.summary_type is Summary.NONE:
            return ""
        if self.summary_type is Summary.AVERAGE:
            value = self.avg
        elif self.summary_type is Summary.SUM:
            value = self.sum
        elif self.summary_type is Summary.COUNT:
            value = self.cnt
        else:
            raise ValueError(f"Invalid summary_type={self.summary_type!r}.")
        return ("{name} {value" + self.type_fmt + "}").format(
            name=self.name,
            value=value,
        )


class MetricManager:
    def __init__(self, metrics: list[MetricCollector]):
        self.metrics = list(metrics)

    def all_reduce(self, device: torch.device) -> None:
        for metric in self.metrics:
            metric.all_reduce(device)

    def summary_all(self, split_string: str = "  ") -> str:
        return split_string.join(
            summary for metric in self.metrics
            if (summary := metric.summary())
        )

    def get_all_value_dict(self) -> dict[str, float]:
        return {metric.name: metric.get_value() for metric in self.metrics}
