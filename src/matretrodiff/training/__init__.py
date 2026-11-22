from .matching import (
    AssignmentResult,
    MatchLossOutput,
    batched_linear_sum_assignment,
    classification_match_cost,
    gather_targets_by_assignment,
    permutation_invariant_cross_entropy,
)
from .ema import (
    EMAWrapper,
    build_ema_scheduler_from_config,
    create_ema_wrapper,
)
from .distributed import (
    DistributedEvalSampler,
    cleanup_distributed,
    distributed_barrier,
    init_distributed_from_env,
    is_distributed_initialized,
    is_main_process,
    resolve_shared_run_name,
)
from .metrics import MetricCollector, MetricManager, Summary
__all__ = [
    "AssignmentResult",
    "DistributedEvalSampler",
    "EMAWrapper",
    "MetricCollector",
    "MetricManager",
    "MatchLossOutput",
    "Summary",
    "USD3TrainEpochConfig",
    "USD3TrainingStepOutput",
    "batched_linear_sum_assignment",
    "build_ema_scheduler_from_config",
    "classification_match_cost",
    "cleanup_distributed",
    "create_ema_wrapper",
    "distributed_barrier",
    "evaluate_usd3_loss",
    "gather_targets_by_assignment",
    "init_distributed_from_env",
    "is_distributed_initialized",
    "is_main_process",
    "permutation_invariant_cross_entropy",
    "progress_iter",
    "resolve_shared_run_name",
    "sample_time_steps",
    "train_usd3_epoch",
    "usd3_set_training_step",
]


def __getattr__(name: str):
    if name in {
        "USD3TrainingStepOutput",
        "sample_time_steps",
        "usd3_set_training_step",
    }:
        from importlib import import_module

        usd3 = import_module(".usd3", __name__)
        return getattr(usd3, name)
    if name in {
        "USD3TrainEpochConfig",
        "evaluate_usd3_loss",
        "progress_iter",
        "train_usd3_epoch",
    }:
        from importlib import import_module

        loop = import_module(".loop", __name__)
        return getattr(loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
