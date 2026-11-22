from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from matretrodiff.data import MaterialDiffusionDataset
from matretrodiff.diffusion import (
    DiscreteUSD3Scheduler,
)
from matretrodiff.inference.config import (
    load_inference_config,
    load_inference_schedule_config,
    resolve_inference_param_paths,
    resolve_max_precursors,
    resolve_model_config_path,
    resolve_num_steps_arg,
    resolve_sample_times,
    resolve_schedule_config_path,
    run_args,
    validate_precursor_table,
)
from matretrodiff.models import build_model_from_config
from matretrodiff.evaluation import (
    rank_repeated_sample_tensor,
)
from matretrodiff.evaluation.records import sample_to_record
from matretrodiff.evaluation.repeated_sampling import (
    default_metrics_path,
    repeated_metrics_payload,
    resolve_store_points,
    resolve_top_k,
)
from matretrodiff.sampling import (
    USD3SamplingConfig,
    USD3StaticSamplingCache,
    sample_usd3_batch_repeated,
)
from matretrodiff.runtime import (
    build_marginal,
    resolve_device,
)
from matretrodiff.training.checkpoint import (
    load_inference_checkpoint,
    load_model_state_dict,
)
from matretrodiff.training.train_state import (
    effective_num_backward_steps,
    resolve_num_backward_steps,
)
from matretrodiff.utils.progress import progress_iter


def build_arg_parser(
    description: str = "Run USD3 set diffusion inference.",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint containing a model state dict.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "Optional training run directory. Defaults model config, "
            "schedule config, num-steps, max-precursors, and inference "
            "params from saved run metadata."
        ),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="JSONL file written with sampled precursor sets.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Optional model JSON. Defaults to checkpoint model_config.",
    )
    parser.add_argument(
        "--precursor-table",
        type=Path,
        default=None,
        help=(
            "Optional saved precursor_table.json to validate index mapping. "
            "Explicit value overrides params-dir lookup."
        ),
    )
    parser.add_argument(
        "--inference-params-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory saved by training with precursor_table.json "
            "and marginal_distribution.json."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory used for dataset-prefix file lookup.",
    )
    parser.add_argument(
        "--dataset",
        choices=["retro", "ceder"],
        default=None,
        help="Optional benchmark prefix for files in data-dir.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="Explicit split CSV path.",
    )
    parser.add_argument(
        "--precursor-id-json",
        type=Path,
        default=None,
        help=(
            "Explicit precursor ID JSON path. Empty precursor is remapped to "
            "model index 0, or prepended when absent."
        ),
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to sample.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of target rows sampled per batch.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker process count.",
    )
    parser.add_argument(
        "--max-precursors",
        type=int,
        default=None,
        help=(
            "Fixed generated set size. Defaults to the value saved in "
            "--run-dir, then 8."
        ),
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help=(
            "Training diffusion timestep count. Use 0 for continuous-time "
            "checkpoints. Defaults to the value saved in --run-dir, then "
            "1000."
        ),
    )
    parser.add_argument(
        "--num-backward-steps",
        type=int,
        default=-1,
        help=(
            "Reverse sampling steps. Use -1 to match --num-steps in "
            "discrete mode. Required as a positive integer when "
            "--num-steps=0."
        ),
    )
    parser.add_argument(
        "--schedule-config",
        type=Path,
        default=None,
        help=(
            "Optional JSON for diffusion schedule parameters. Defaults to "
            "--run-dir/schedule_config.json when --run-dir is provided, then "
            "checkpoint schedule_config when available."
        ),
    )
    parser.add_argument(
        "--simplified-max-val",
        type=float,
        default=1.0,
        help="Clip value stored on the USD3 scheduler.",
    )
    parser.add_argument(
        "--marginal-json",
        type=Path,
        default=None,
        help=(
            "Optional custom noise marginal JSON by precursor formula. "
            "Explicit value overrides params-dir lookup."
        ),
    )
    parser.add_argument(
        "--sample-times",
        type=int,
        default=None,
        help=(
            "Number of independent sampled sets per target row. Must be "
            "at least 100 for repeated-sampling metrics."
        ),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help=(
            "Deprecated alias for --sample-times. If both are passed they "
            "must match."
        ),
    )
    parser.add_argument(
        "--store-gap",
        type=int,
        default=100,
        help=(
            "Store aggregate metrics every this many samples. Must be at "
            "least 100 and a multiple of 100. The final sample-times point "
            "is always stored even when not divisible by store-gap."
        ),
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Compute Combo@1 through Combo@K.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help=(
            "Optional JSON file for aggregate metrics at each stored sample "
            "count. Defaults to '<output-path>.metrics.json'."
        ),
    )
    parser.add_argument(
        "--allow-nonstrict-load",
        dest="allow_nonstrict_load",
        action="store_true",
        help=(
            "Load model weights with strict=False. Use only for intentional "
            "architecture-compatible checkpoint migrations."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device string. Omit to prefer cuda when available.",
    )
    parser.add_argument(
        "--scilence",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return build_arg_parser().parse_args()


load_checkpoint = load_inference_checkpoint


@torch.inference_mode()
def write_inference_jsonl(
    model,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    sampling_config: USD3SamplingConfig,
    formulas: list[str],
    output_path: Path,
    metrics_path: Path,
    sample_times: int,
    store_gap: int,
    store_points: list[int],
    top_k: tuple[int, ...],
    num_steps: int,
    num_backward_steps: int,
    device: torch.device,
    show_progress: bool = True,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    ranked_by_sample_time: dict[int, list[list[dict[str, object]]]] = {
        int(point): []
        for point in store_points
    }
    target_rows = []
    target_formulas = []
    static_cache = USD3StaticSamplingCache()
    sample_records: list[str] = []

    for batch in progress_iter(loader, show_progress, "infer"):
        stacked = sample_usd3_batch_repeated(
            model=model,
            batch=batch,
            scheduler=scheduler,
            marginal=marginal,
            config=sampling_config,
            device=device,
            num_samples=sample_times,
            static_cache=static_cache,
        ).cpu()
        target_rows.append(batch.precursor_indices.cpu())
        target_formulas.extend(batch.target_formulas)
        for point in store_points:
            ranked_by_sample_time[int(point)].extend(
                rank_repeated_sample_tensor(stacked[:, :int(point)]),
            )
        for row_pos, row_index in enumerate(batch.row_indices.tolist()):
            record = {
                "row_index": int(row_index),
                "target_formula": batch.target_formulas[row_pos],
                "ground_truth": sample_to_record(
                    batch.precursor_indices[row_pos],
                    formulas,
                ),
                "samples": [
                    sample_to_record(stacked[row_pos, idx], formulas)
                    for idx in range(sample_times)
                ],
            }
            sample_records.append(json.dumps(record, ensure_ascii=False))
    target = (
        torch.cat(target_rows, dim=0)
        if target_rows
        else torch.empty((0, 0), dtype=torch.long)
    )
    metrics = repeated_metrics_payload(
        ranked_by_sample_time=ranked_by_sample_time,
        target=target,
        target_formulas=target_formulas,
        sample_times=sample_times,
        store_gap=store_gap,
        store_points=store_points,
        top_k=top_k,
        num_steps=num_steps,
        num_backward_steps=num_backward_steps,
        extra={
            "time_mode": scheduler.time_mode,
            "num_rows": int(len(target_formulas)),
        },
    )
    with output_path.open("w", encoding="utf-8") as f:
        if sample_records:
            f.write("\n".join(sample_records))
            f.write("\n")
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def main() -> int:
    args = parse_args()
    sample_times = resolve_sample_times(args)
    store_points = resolve_store_points(sample_times, args.store_gap)
    top_k = resolve_top_k(args.topk)
    metrics_path = (
        args.metrics_path
        if args.metrics_path is not None
        else default_metrics_path(args.output_path)
    )
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    saved_args = run_args(args.run_dir)
    model_config_path = resolve_model_config_path(args)
    schedule_config_path = resolve_schedule_config_path(args)
    max_precursors = resolve_max_precursors(args, saved_args)
    num_steps = resolve_num_steps_arg(args, saved_args)
    precursor_table_path, marginal_json_path = resolve_inference_param_paths(
        args,
    )
    dataset = MaterialDiffusionDataset(
        data_dir=args.data_dir,
        dataset=args.dataset,
        split_csv=args.split_csv,
        precursor_id_json=args.precursor_id_json,
        split=args.split,
        max_precursors=max_precursors,
        include_precursor_library=True,
    )
    formulas = validate_precursor_table(
        dataset.precursor_formulas,
        precursor_table_path,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=dataset.collate_fn,
    )
    config = load_inference_config(checkpoint, model_config_path)
    schedule_config = load_inference_schedule_config(
        checkpoint,
        schedule_config_path,
    )
    resolved_num_backward_steps = resolve_num_backward_steps(
        args.num_backward_steps,
        num_steps,
    )
    infer_num_backward_steps = effective_num_backward_steps(
        resolved_num_backward_steps,
        num_steps,
    )
    model = build_model_from_config(config).to(device)
    load_model_state_dict(
        model,
        checkpoint["model"],
        allow_nonstrict_load=args.allow_nonstrict_load,
        label="inference_model",
    )
    model.eval()
    scheduler = DiscreteUSD3Scheduler(
        num_steps=num_steps,
        num_classes=len(formulas),
        schedule_config=schedule_config,
        simplified_max_val=args.simplified_max_val,
    )
    marginal = build_marginal(formulas, marginal_json_path, device)
    sampling_config = USD3SamplingConfig(
        num_backward_steps=resolved_num_backward_steps,
        cache_precursor_anchor=True,
        cache_precursor_embeddings=True,
    )
    write_inference_jsonl(
        model=model,
        loader=loader,
        scheduler=scheduler,
        marginal=marginal,
        sampling_config=sampling_config,
        formulas=formulas,
        output_path=args.output_path,
        metrics_path=metrics_path,
        sample_times=sample_times,
        store_gap=args.store_gap,
        store_points=store_points,
        top_k=top_k,
        num_steps=num_steps,
        num_backward_steps=infer_num_backward_steps,
        device=device,
        show_progress=not args.scilence,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
