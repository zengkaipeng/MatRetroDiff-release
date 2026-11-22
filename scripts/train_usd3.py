from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from matretrodiff.data import MaterialDiffusionDataset
from matretrodiff.diffusion import DiscreteUSD3Scheduler
from matretrodiff.evaluation import (
    evaluate_combo_top1,
    evaluate_combo_topk_repeated,
)
from matretrodiff.models import (
    MaterialDiffusionBackbone,
    build_model_from_config,
)
from matretrodiff.sampling import USD3SamplingConfig
from matretrodiff.training import (
    USD3TrainEpochConfig,
    create_ema_wrapper,
    evaluate_usd3_loss,
    train_usd3_epoch,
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
from matretrodiff.runtime import (
    build_marginal,
    resolve_device,
    seed_everything,
)


def build_arg_parser() -> argparse.ArgumentParser:
    return build_usd3_arg_parser()


def parse_args() -> argparse.Namespace:
    parser = build_arg_parser()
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


def run_validation(
    model: MaterialDiffusionBackbone,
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
        return evaluate_combo_top1(
            model=model,
            loader=val_loader,
            scheduler=scheduler,
            marginal=marginal,
            config=sampling_config,
            device=device,
            show_progress=show_progress,
            desc=f"val epoch {epoch}",
        )
    return evaluate_combo_topk_repeated(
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


def main() -> int:
    cli_args = parse_args()
    initial_device = resolve_device(cli_args.device)
    checkpoint_path = resolve_checkpoint_path(
        cli_args.checkpoint,
        cli_args.resume_all,
    )
    full_checkpoint = None
    model_weight_state = None
    if checkpoint_path is not None and cli_args.resume_all:
        full_checkpoint = load_full_training_checkpoint(
            checkpoint_path,
            initial_device,
        )
    elif checkpoint_path is not None:
        model_weight_state = load_model_weight_checkpoint(
            checkpoint_path,
            initial_device,
        )
    args = (
        args_from_full_checkpoint(cli_args, full_checkpoint)
        if full_checkpoint is not None
        else cli_args
    )
    validate_training_args(args, full_checkpoint)
    seed_everything(args.seed)
    device = initial_device
    run_dir = resolve_run_dir(args.output_dir, args.log_name)
    eval_sample_time = resolve_eval_sample_time(args.eval_sample_time)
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
        precursor_id_json=args.precursor_id_json,
        split="val",
        max_precursors=args.max_precursors,
        include_precursor_library=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=dataset.collate_fn,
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
    )

    model = build_model_from_config(config)
    model = model.to(device)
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
    log_path = run_dir / "training_log.json"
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
    if full_checkpoint is not None:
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
    for epoch in range(start_epoch, args.epochs + 1):
        warmup_lr_scheduler = create_epoch_warmup_scheduler(
            optimizer,
            loader,
            args,
            epoch,
        )
        train_metrics = train_usd3_epoch(
            model,
            loader,
            scheduler,
            marginal,
            optimizer,
            train_config,
            device,
            show_progress=not args.scilence,
            desc=f"train epoch {epoch}",
            ema=ema,
            warmup_lr_scheduler=warmup_lr_scheduler,
        )
        if ema is None:
            val_loss_metrics = evaluate_usd3_loss(
                model,
                val_loader,
                scheduler,
                marginal,
                train_config,
                device,
                show_progress=False,
                desc=f"val loss epoch {epoch}",
            )
        else:
            with ema.apply_ema_weights():
                val_loss_metrics = evaluate_usd3_loss(
                    model,
                    val_loader,
                    scheduler,
                    marginal,
                    train_config,
                    device,
                    show_progress=False,
                    desc=f"val loss epoch {epoch}",
                )
        val_metrics = None
        if args.eval_every > 0 and epoch % args.eval_every == 0:
            if ema is None:
                val_metrics = run_validation(
                    model,
                    val_loader,
                    scheduler,
                    marginal,
                    eval_sampling_config,
                    eval_sample_time,
                    device,
                    not args.scilence,
                    epoch,
                )
            else:
                with ema.apply_ema_weights():
                    val_metrics = run_validation(
                        model,
                        val_loader,
                        scheduler,
                        marginal,
                        eval_sampling_config,
                        eval_sample_time,
                        device,
                        not args.scilence,
                        epoch,
                    )
            best_val_combo_1 = max(
                best_val_combo_1,
                val_metrics.get("combo_1", float("-inf")),
            )
            val_score = val_metrics[best_val_metric]
            if val_score > best_val_score:
                best_val_score = val_score
                best_path = (
                    run_dir / "best_val_combo_1.pt"
                    if eval_sample_time == 1
                    else run_dir / "best_val_mrr.pt"
                )
                best_val_combo_1 = val_metrics["combo_1"]
                torch.save(
                    weight_checkpoint_payload(
                        model=model,
                        ema=ema,
                    ),
                    best_path,
                )
            val_row = {"epoch": int(epoch)}
            val_row.update(
                {key: float(value) for key, value in val_metrics.items()}
            )
            val_curve.append(val_row)
        val_loss_row = {"epoch": int(epoch)}
        val_loss_row.update(
            {key: float(value) for key, value in val_loss_metrics.items()}
        )
        val_loss_curve.append(val_loss_row)
        train_row = {"epoch": int(epoch)}
        train_row.update(
            {key: float(value) for key, value in train_metrics.items()}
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
                f"val_{best_val_metric}={val_metrics[best_val_metric]:.4f}"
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
        step_epoch_lr_scheduler(lr_scheduler, args, epoch)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
