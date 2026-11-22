from __future__ import annotations

import argparse
import json
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from matretrodiff.data import MaterialDiffusionDataset
from matretrodiff.diffusion import DiscreteUSD3Scheduler
from matretrodiff.evaluation import (
    combo_top1_metrics,
    combo_topk_metrics,
    rank_repeated_sample_tensor,
)
from matretrodiff.models import build_model_from_config
from matretrodiff.runtime import build_marginal, seed_everything
from matretrodiff.sampling import (
    USD3SamplingConfig,
    USD3StaticSamplingCache,
    sample_usd3_batch,
    sample_usd3_batch_repeated,
)
from matretrodiff.training import (
    DistributedEvalSampler,
    EMAWrapper,
    MetricCollector,
    MetricManager,
    USD3TrainEpochConfig,
    cleanup_distributed,
    create_ema_wrapper,
    distributed_barrier,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from matretrodiff.training.checkpoint import (
    full_checkpoint_payload,
    load_full_training_checkpoint,
    load_model_state_dict,
    load_model_weight_checkpoint,
    resolve_checkpoint_path,
    restore_training_state,
    weight_checkpoint_payload,
)
from matretrodiff.training.cli import build_usd3_arg_parser
from matretrodiff.training.config import (
    args_from_full_checkpoint,
    resolve_training_configs,
    validate_training_args,
)
from matretrodiff.training.lr import (
    create_epoch_warmup_scheduler,
    create_lr_scheduler,
    step_epoch_lr_scheduler,
    warmup_epochs,
)
from matretrodiff.training.run_io import (
    load_training_history,
    resolve_run_dir,
    save_run_metadata,
    save_training_log,
)
from matretrodiff.training.train_state import (
    effective_num_backward_steps,
    resolve_eval_sample_time,
    resolve_num_backward_steps,
    should_save_periodic,
)
from matretrodiff.training.usd3 import usd3_set_training_step
from matretrodiff.utils.progress import progress_iter


def parse_args() -> argparse.Namespace:
    parser = build_usd3_arg_parser(
        description="DDP train USD3* set diffusion.",
    )
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help="Use pinned-memory DataLoader batches.",
    )
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        type=int,
        default=-1,
        help="Local rank supplied by torchrun when present.",
    )
    return parser.parse_args()


def print_startup_summary(
    args: argparse.Namespace,
    run_dir,
    dataset: MaterialDiffusionDataset,
    val_dataset: MaterialDiffusionDataset,
    config: dict,
    head_mode: str,
    eval_sample_time: int,
    eval_num_backward_steps: int,
    device: torch.device,
    ema_config: dict | None,
    schedule_config_dict: dict,
) -> None:
    summary = {
        "args": {
            key: str(value)
            for key, value in sorted(vars(args).items())
        },
        "resolved": {
            "run_dir": str(run_dir),
            "device": str(device),
            "head_mode": head_mode,
            "time_mode": (
                "continuous" if int(args.num_steps) == 0 else "discrete"
            ),
            "eval_sample_time": int(eval_sample_time),
            "eval_num_backward_steps": int(eval_num_backward_steps),
            "warmup_epochs": warmup_epochs(args),
            "val_batch_size": (
                int(args.batch_size)
                if int(args.val_bs) <= 0 else int(args.val_bs)
            ),
            "train_rows": len(dataset),
            "val_rows": len(val_dataset),
            "num_precursor_classes": len(dataset.precursor_formulas),
            "rank": int(getattr(args, "rank", 0)),
            "world_size": int(getattr(args, "world_size", 1)),
        },
        "model_config": config,
        "ema_config": ema_config,
        "schedule_config": schedule_config_dict,
    }
    print(
        "startup_summary="
        + json.dumps(summary, indent=2, sort_keys=True, default=str),
        flush=True,
    )


def train_usd3_epoch_ddp(
    model: DistributedDataParallel,
    online_model,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    config: USD3TrainEpochConfig,
    device: torch.device,
    show_progress: bool,
    desc: str,
    ema: EMAWrapper | None,
    warmup_lr_scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
) -> dict[str, float]:
    model.train()
    manager = MetricManager([
        MetricCollector("loss"),
        MetricCollector("ce"),
        MetricCollector("vlb"),
    ])
    for batch in progress_iter(loader, show_progress, desc):
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = usd3_set_training_step(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            coeff_ce=config.coeff_ce,
            coeff_vlb=config.coeff_vlb,
            simplified_vlb=not config.exact_vlb,
            set_loss_mode=config.set_loss_mode,
        )
        out.loss.loss.backward()
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                online_model.parameters(),
                config.grad_clip,
            )
        optimizer.step()
        if warmup_lr_scheduler is not None:
            warmup_lr_scheduler.step()
        if ema is not None:
            ema.update()

        batch_size = int(batch.precursor_indices.size(0))
        manager.metrics[0].update(
            out.loss.loss.item() * batch_size,
            batch_size,
        )
        manager.metrics[1].update(
            out.loss.ce_loss.item() * batch_size,
            batch_size,
        )
        manager.metrics[2].update(
            out.loss.vlb_loss.item() * batch_size,
            batch_size,
        )

    manager.all_reduce(device)
    return manager.get_all_value_dict()


@torch.no_grad()
def evaluate_usd3_loss_ddp(
    model,
    online_model,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3TrainEpochConfig,
    device: torch.device,
    show_progress: bool,
    desc: str,
) -> dict[str, float]:
    model.eval()
    manager = MetricManager([
        MetricCollector("loss"),
        MetricCollector("ce"),
        MetricCollector("vlb"),
    ])
    for batch in progress_iter(loader, show_progress, desc):
        batch = batch.to(device)
        out = usd3_set_training_step(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            coeff_ce=config.coeff_ce,
            coeff_vlb=config.coeff_vlb,
            simplified_vlb=not config.exact_vlb,
            set_loss_mode=config.set_loss_mode,
        )
        batch_size = int(batch.precursor_indices.size(0))
        manager.metrics[0].update(
            out.loss.loss.item() * batch_size,
            batch_size,
        )
        manager.metrics[1].update(
            out.loss.ce_loss.item() * batch_size,
            batch_size,
        )
        manager.metrics[2].update(
            out.loss.vlb_loss.item() * batch_size,
            batch_size,
        )

    manager.all_reduce(device)
    return manager.get_all_value_dict()


@torch.no_grad()
def evaluate_combo_top1_ddp(
    model,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3SamplingConfig,
    device: torch.device,
    show_progress: bool,
    desc: str,
) -> dict[str, float]:
    local_preds = []
    local_targets = []
    local_formulas = []
    static_cache = USD3StaticSamplingCache()
    for batch in progress_iter(loader, show_progress, desc):
        pred = sample_usd3_batch(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            config=config,
            device=device,
            static_cache=static_cache,
        )
        local_preds.append(pred.cpu())
        local_targets.append(batch.precursor_indices.cpu())
        local_formulas.extend(batch.target_formulas)

    max_precursors = int(getattr(loader.dataset, "max_precursors", 0))
    pred = (
        torch.cat(local_preds, dim=0)
        if local_preds
        else torch.empty((0, max_precursors), dtype=torch.long)
    )
    target = (
        torch.cat(local_targets, dim=0)
        if local_targets
        else torch.empty((0, max_precursors), dtype=torch.long)
    )
    payload = (pred, target, local_formulas)
    gathered: list[Any] = [None for _idx in range(dist.get_world_size())]
    dist.all_gather_object(gathered, payload)

    metrics: dict[str, float] | None = None
    if dist.get_rank() == 0:
        pred_rows = []
        target_rows = []
        target_formulas = []
        for pred_part, target_part, formulas_part in gathered:
            pred_rows.append(pred_part)
            target_rows.append(target_part)
            target_formulas.extend(formulas_part)
        all_preds = (
            torch.cat(pred_rows, dim=0)
            if pred_rows
            else torch.empty((0, max_precursors), dtype=torch.long)
        )
        all_targets = (
            torch.cat(target_rows, dim=0)
            if target_rows
            else torch.empty((0, max_precursors), dtype=torch.long)
        )
        metrics = combo_top1_metrics(
            all_preds,
            all_targets,
            target_formulas=target_formulas,
        )
    metric_box = [metrics]
    dist.broadcast_object_list(metric_box, src=0)
    return metric_box[0]


@torch.no_grad()
def evaluate_combo_topk_repeated_ddp(
    model,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3SamplingConfig,
    device: torch.device,
    sample_times: int,
    show_progress: bool,
    desc: str,
) -> dict[str, float]:
    local_ranked = []
    local_targets = []
    local_formulas = []
    static_cache = USD3StaticSamplingCache()
    for batch in progress_iter(loader, show_progress, desc):
        samples = sample_usd3_batch_repeated(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            config=config,
            device=device,
            num_samples=sample_times,
            static_cache=static_cache,
        ).cpu()
        local_ranked.extend(rank_repeated_sample_tensor(samples))
        local_targets.append(batch.precursor_indices.cpu())
        local_formulas.extend(batch.target_formulas)

    target = (
        torch.cat(local_targets, dim=0)
        if local_targets
        else torch.empty(
            (0, int(getattr(loader.dataset, "max_precursors", 0))),
            dtype=torch.long,
        )
    )
    payload = (local_ranked, target, local_formulas)
    gathered: list[Any] = [None for _idx in range(dist.get_world_size())]
    dist.all_gather_object(gathered, payload)

    metrics: dict[str, float] | None = None
    if dist.get_rank() == 0:
        ranked_rows = []
        target_rows = []
        target_formulas = []
        for ranked_part, target_part, formulas_part in gathered:
            ranked_rows.extend(ranked_part)
            target_rows.append(target_part)
            target_formulas.extend(formulas_part)
        all_targets = (
            torch.cat(target_rows, dim=0)
            if target_rows
            else torch.empty(
                (0, int(getattr(loader.dataset, "max_precursors", 0))),
                dtype=torch.long,
            )
        )
        metrics = combo_topk_metrics(
            ranked_rows,
            all_targets,
            target_formulas=target_formulas,
        )
    metric_box = [metrics]
    dist.broadcast_object_list(metric_box, src=0)
    return metric_box[0]


def run_validation_ddp(
    model,
    val_loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    sampling_config: USD3SamplingConfig,
    eval_sample_time: int,
    device: torch.device,
    show_progress: bool,
    epoch: int,
) -> dict[str, float]:
    if eval_sample_time == 1:
        return evaluate_combo_top1_ddp(
            model=model,
            loader=val_loader,
            scheduler=scheduler,
            marginal=marginal,
            config=sampling_config,
            device=device,
            show_progress=show_progress,
            desc=f"val epoch {epoch}",
        )
    return evaluate_combo_topk_repeated_ddp(
        model=model,
        loader=val_loader,
        scheduler=scheduler,
        marginal=marginal,
        config=sampling_config,
        device=device,
        sample_times=eval_sample_time,
        show_progress=show_progress,
        desc=f"val epoch {epoch}",
    )


def _wrap_ddp(model, args, device: torch.device) -> DistributedDataParallel:
    if device.type == "cuda":
        return DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
        )
    return DistributedDataParallel(model)


def main() -> int:
    cli_args = parse_args()
    device, verbose = init_distributed_from_env(cli_args)
    try:
        checkpoint_path = resolve_checkpoint_path(
            cli_args.checkpoint,
            cli_args.resume_all,
        )
        full_checkpoint = None
        model_weight_state = None
        if checkpoint_path is not None and cli_args.resume_all:
            full_checkpoint = load_full_training_checkpoint(
                checkpoint_path,
                device,
            )
        elif checkpoint_path is not None:
            model_weight_state = load_model_weight_checkpoint(
                checkpoint_path,
                device,
            )
        args = (
            args_from_full_checkpoint(cli_args, full_checkpoint)
            if full_checkpoint is not None
            else cli_args
        )
        args.log_name = resolve_shared_run_name(args.log_name)
        validate_training_args(args, full_checkpoint)
        seed_everything(args.seed + int(getattr(args, "rank", 0)))

        run_dir = resolve_run_dir(args.output_dir, args.log_name)
        eval_sample_time = resolve_eval_sample_time(
            args.eval_sample_time,
        )
        resolved_num_backward_steps = resolve_num_backward_steps(
            args.num_backward_steps,
            args.num_steps,
        )
        eval_num_backward_steps = effective_num_backward_steps(
            resolved_num_backward_steps,
            args.num_steps,
        )
        config, ema_config, schedule_config, schedule_config_dict = (
            resolve_training_configs(args, full_checkpoint)
        )

        dataset = MaterialDiffusionDataset(
            data_dir=args.data_dir,
            dataset=args.dataset,
            split_csv=args.split_csv,
            precursor_id_json=args.precursor_id_json,
            split="train",
            max_precursors=args.max_precursors,
            include_precursor_library=True,
        )
        val_dataset = MaterialDiffusionDataset(
            data_dir=args.data_dir,
            dataset=args.dataset,
            split_csv=args.split_csv,
            precursor_id_json=(
                args.val_precursor_id_json
                if args.val_precursor_id_json is not None
                else args.precursor_id_json
            ),
            split="val",
            max_precursors=args.max_precursors,
            include_precursor_library=True,
        )
        train_sampler = DistributedSampler(dataset, shuffle=True)
        val_sampler = DistributedEvalSampler(val_dataset)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=dataset.collate_fn,
            sampler=train_sampler,
            pin_memory=args.pin_memory,
        )
        val_batch_size = (
            int(args.batch_size)
            if int(args.val_bs) <= 0 else int(args.val_bs)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=val_dataset.collate_fn,
            sampler=val_sampler,
            pin_memory=args.pin_memory,
        )

        model = build_model_from_config(config).to(device)
        ema = (
            create_ema_wrapper(model, ema_config)
            if ema_config is not None
            else None
        )

        scheduler = DiscreteUSD3Scheduler(
            num_steps=args.num_steps,
            num_classes=len(dataset.precursor_formulas),
            schedule_config=schedule_config,
            simplified_max_val=args.simplified_max_val,
        )
        marginal = build_marginal(
            dataset.precursor_formulas,
            args.marginal_json,
            device,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        lr_scheduler = create_lr_scheduler(optimizer, args)
        if full_checkpoint is not None:
            restore_training_state(
                full_checkpoint,
                model,
                optimizer,
                lr_scheduler,
                ema,
            )
        elif model_weight_state is not None:
            load_model_state_dict(
                model,
                model_weight_state,
                allow_nonstrict_load=args.allow_nonstrict_load,
                label="initial_model",
            )

        ddp_model = _wrap_ddp(model, args, device)

        log_path = run_dir / "training_log.json"
        if verbose:
            save_run_metadata(
                run_dir,
                args,
                config,
                dataset.precursor_formulas,
                marginal,
                dataset.precursor_mapping_info,
                ema_config,
                schedule_config_dict,
            )
            print_startup_summary(
                args=args,
                run_dir=run_dir,
                dataset=dataset,
                val_dataset=val_dataset,
                config=config,
                head_mode=head_mode,
                eval_sample_time=eval_sample_time,
                eval_num_backward_steps=eval_num_backward_steps,
                device=device,
                ema_config=ema_config,
                schedule_config_dict=schedule_config_dict,
            )
            print(f"run_dir={run_dir}", flush=True)
        distributed_barrier()

        best_val_combo_1 = (
            float(full_checkpoint["best_val_combo_1"])
            if full_checkpoint is not None
            else float("-inf")
        )
        best_val_score = (
            float(full_checkpoint["best_val_score"])
            if full_checkpoint is not None
            else float("-inf")
        )
        best_val_metric = (
            str(full_checkpoint["best_val_metric"])
            if full_checkpoint is not None
            else "combo_1" if eval_sample_time == 1 else "mrr"
        )
        if full_checkpoint is not None and verbose:
            train_curve, val_loss_curve, val_curve = load_training_history(
                log_path,
            )
        else:
            train_curve = []
            val_loss_curve = []
            val_curve = []
        start_epoch = (
            int(full_checkpoint["epoch"]) + 1
            if full_checkpoint is not None
            else 1
        )
        train_config = USD3TrainEpochConfig(
            coeff_ce=args.coeff_ce,
            coeff_vlb=args.coeff_vlb,
            exact_vlb=args.exact_vlb,
            grad_clip=args.grad_clip,
            set_loss_mode=args.set_loss_mode,
        )
        eval_sampling_config = USD3SamplingConfig(
            num_backward_steps=resolved_num_backward_steps,
            cache_precursor_anchor=True,
            cache_precursor_embeddings=True,
        )
        show_progress = verbose and not args.scilence
        for epoch in range(start_epoch, args.epochs + 1):
            train_sampler.set_epoch(epoch)
            warmup_lr_scheduler = create_epoch_warmup_scheduler(
                optimizer,
                loader,
                args,
                epoch,
            )
            train_metrics = train_usd3_epoch_ddp(
                model=ddp_model,
                online_model=model,
                loader=loader,
                scheduler=scheduler,
                marginal=marginal,
                optimizer=optimizer,
                config=train_config,
                device=device,
                show_progress=show_progress,
                desc=f"train epoch {epoch}",
                ema=ema,
                warmup_lr_scheduler=warmup_lr_scheduler,
            )
            if ema is None:
                val_loss_metrics = evaluate_usd3_loss_ddp(
                    model=ddp_model,
                    online_model=model,
                    loader=val_loader,
                    scheduler=scheduler,
                    marginal=marginal,
                    config=train_config,
                    device=device,
                    show_progress=False,
                    desc=f"val loss epoch {epoch}",
                )
            else:
                with ema.apply_ema_weights():
                    val_loss_metrics = evaluate_usd3_loss_ddp(
                        model=ddp_model,
                        online_model=model,
                        loader=val_loader,
                        scheduler=scheduler,
                        marginal=marginal,
                        config=train_config,
                        device=device,
                        show_progress=False,
                        desc=f"val loss epoch {epoch}",
                    )
            val_metrics = None
            if args.eval_every > 0 and epoch % args.eval_every == 0:
                if ema is None:
                    val_metrics = run_validation_ddp(
                        model,
                        val_loader,
                        scheduler,
                        marginal,
                        eval_sampling_config,
                        eval_sample_time,
                        device,
                        show_progress,
                        epoch,
                    )
                else:
                    with ema.apply_ema_weights():
                        val_metrics = run_validation_ddp(
                            model,
                            val_loader,
                            scheduler,
                            marginal,
                            eval_sampling_config,
                            eval_sample_time,
                            device,
                            show_progress,
                            epoch,
                        )
                best_val_combo_1 = max(
                    best_val_combo_1,
                    val_metrics.get("combo_1", float("-inf")),
                )
                val_score = val_metrics[best_val_metric]
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_val_combo_1 = val_metrics["combo_1"]
                    if verbose:
                        best_path = (
                            run_dir / "best_val_combo_1.pt"
                            if eval_sample_time == 1
                            else run_dir / "best_val_mrr.pt"
                        )
                        torch.save(
                            weight_checkpoint_payload(model, ema),
                            best_path,
                        )
                if verbose:
                    val_row = {"epoch": int(epoch)}
                    val_row.update(
                        {
                            key: float(value)
                            for key, value in val_metrics.items()
                        },
                    )
                    val_curve.append(val_row)

            step_epoch_lr_scheduler(lr_scheduler, args, epoch)
            if verbose:
                val_loss_row = {"epoch": int(epoch)}
                val_loss_row.update(
                    {
                        key: float(value)
                        for key, value in val_loss_metrics.items()
                    },
                )
                val_loss_curve.append(val_loss_row)
                train_row = {"epoch": int(epoch)}
                train_row.update(
                    {
                        key: float(value)
                        for key, value in train_metrics.items()
                    },
                )
                train_curve.append(train_row)
                save_training_log(
                    path=log_path,
                    args=args,
                    run_dir=run_dir,
                    train_curve=train_curve,
                    val_loss_curve=val_loss_curve,
                    val_curve=val_curve,
                    best_val_combo_1=best_val_combo_1,
                    best_val_score=best_val_score,
                    best_val_metric=best_val_metric,
                    ema_config=ema_config,
                    schedule_config=schedule_config_dict,
                )
                val_text = ""
                if val_metrics is not None:
                    val_text = (
                        f" val_combo_1={val_metrics['combo_1']:.2f} "
                        f"val_{best_val_metric}="
                        f"{val_metrics[best_val_metric]:.4f}"
                    )
                print(
                    f"epoch={epoch} loss={train_metrics['loss']:.6f} "
                    f"ce={train_metrics['ce']:.6f} "
                    f"vlb={train_metrics['vlb']:.6f}"
                    f" val_loss={val_loss_metrics['loss']:.6f}"
                    f" val_ce={val_loss_metrics['ce']:.6f}"
                    f" val_vlb={val_loss_metrics['vlb']:.6f}"
                    f"{val_text}",
                    flush=True,
                )
                payload = full_checkpoint_payload(
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics or val_loss_metrics,
                    args=args,
                    model_config=config,
                    best_val_combo_1=best_val_combo_1,
                    best_val_score=best_val_score,
                    best_val_metric=best_val_metric,
                    ema=ema,
                    ema_config=ema_config,
                    schedule_config=schedule_config_dict,
                )
                torch.save(payload, run_dir / "last.pt")
                if should_save_periodic(
                    epoch,
                    args.save_start,
                    args.save_every,
                ):
                    torch.save(
                        weight_checkpoint_payload(model, ema),
                        run_dir / f"epoch_{epoch:04d}.pt",
                    )
            distributed_barrier()
        return 0
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    raise SystemExit(main())
