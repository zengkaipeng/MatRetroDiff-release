from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


def is_distributed_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_main_process() -> bool:
    return not is_distributed_initialized() or dist.get_rank() == 0


def distributed_barrier() -> None:
    if is_distributed_initialized():
        if dist.get_backend() == "nccl" and torch.cuda.is_available():
            try:
                dist.barrier(device_ids=[torch.cuda.current_device()])
                return
            except TypeError:
                pass
        dist.barrier()


def init_distributed_from_env(args) -> tuple[torch.device, bool]:
    required_env = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required_env if name not in os.environ]
    if missing:
        raise RuntimeError(
            "torchrun environment variables are required for DDP: "
            + ", ".join(missing),
        )

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

    args.rank = rank
    args.world_size = world_size
    args.local_rank = local_rank
    args.local_world_size = local_world_size
    if hasattr(args, "port"):
        args.port = int(os.environ.get("MASTER_PORT", args.port))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        device = torch.device(f"cuda:{local_rank}")
    else:
        backend = "gloo"
        device = torch.device("cpu")

    if backend == "nccl":
        try:
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                device_id=device,
            )
        except TypeError:
            dist.init_process_group(backend=backend, init_method="env://")
    else:
        dist.init_process_group(backend=backend, init_method="env://")
    return device, rank == 0


def resolve_shared_run_name(log_name: str | None) -> str:
    if log_name:
        return log_name
    if not is_distributed_initialized():
        return str(time.time())

    shared_name = [str(time.time()) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(shared_name, src=0)
    return str(shared_name[0])


def cleanup_distributed() -> None:
    if is_distributed_initialized():
        dist.destroy_process_group()


class DistributedEvalSampler(Sampler[int]):
    """Partition evaluation rows across ranks without padding duplicates."""

    def __init__(
        self,
        dataset,
        num_replicas: int | None = None,
        rank: int | None = None,
    ):
        if num_replicas is None:
            num_replicas = (
                dist.get_world_size()
                if is_distributed_initialized()
                else 1
            )
        if rank is None:
            rank = dist.get_rank() if is_distributed_initialized() else 0
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        n_items = len(self.dataset)
        if self.rank >= n_items:
            return 0
        return (n_items - 1 - self.rank) // self.num_replicas + 1
