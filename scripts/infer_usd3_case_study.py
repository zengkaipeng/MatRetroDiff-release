from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from matretrodiff.diffusion import DiscreteUSD3Scheduler
from matretrodiff.inference.case_study import (
    CaseStudyDataset,
    extend_precursor_formulas_with_gt,
    load_case_precursor_formulas,
    load_case_study_rows,
    write_case_study_jsonl,
)
from matretrodiff.inference.config import (
    load_inference_config,
    load_inference_schedule_config,
    resolve_inference_param_paths,
    resolve_max_precursors,
    resolve_model_config_path,
    resolve_num_steps_arg,
    resolve_schedule_config_path,
    run_args,
)
from matretrodiff.models import (
    build_model_from_config,
)
from matretrodiff.runtime import build_marginal, resolve_device
from matretrodiff.sampling import USD3SamplingConfig
from matretrodiff.training.checkpoint import (
    load_inference_checkpoint,
    load_model_state_dict,
)
from matretrodiff.training.train_state import resolve_num_backward_steps


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run USD3 repeated-sampling inference for target-only "
            "case-study rows and export predictions without metrics."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--case-csv",
        type=Path,
        required=True,
        help="CSV containing at least a target column; idx is optional.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Lightweight inference checkpoint containing model weights.",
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
        help="JSONL file written with raw samples and ranked predictions.",
    )
    parser.add_argument(
        "--ranked-csv-path",
        type=Path,
        default=None,
        help="Optional CSV summary of frequency-ranked predictions.",
    )
    parser.add_argument(
        "--ranked-topk",
        type=int,
        default=None,
        help="Optional maximum ranked predictions stored per case row.",
    )
    parser.add_argument(
        "--extend-gt-precursor-labels",
        action="store_true",
        help=(
            "Append case-study gt_precursors formulas missing from the saved "
            "precursor table. This is only valid for extendable-head models."
        ),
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
            "Saved precursor_table.json. Explicit value overrides "
            "params-dir lookup."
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
        "--max-precursors",
        type=int,
        default=None,
        help=(
            "Generated set size. Defaults to the value saved in --run-dir, "
            "then 8."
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
        help="Number of independent sampled sets per target row.",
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


def resolve_case_sample_times(args: argparse.Namespace) -> int:
    sample_times = args.sample_times
    if args.num_samples is not None:
        if sample_times is not None and int(sample_times) != int(args.num_samples):
            raise ValueError(
                "--sample-times and deprecated --num-samples must match "
                "when both are provided."
            )
        sample_times = args.num_samples
    if sample_times is None:
        sample_times = 100
    sample_times = int(sample_times)
    if sample_times <= 0:
        raise ValueError("--sample-times must be positive.")
    return sample_times


def main() -> int:
    args = parse_args()
    sample_times = resolve_case_sample_times(args)
    device = resolve_device(args.device)
    checkpoint = load_inference_checkpoint(args.checkpoint, device)
    saved_args = run_args(args.run_dir)
    model_config_path = resolve_model_config_path(args)
    schedule_config_path = resolve_schedule_config_path(args)
    max_precursors = resolve_max_precursors(args, saved_args)
    num_steps = resolve_num_steps_arg(args, saved_args)
    precursor_table_path, marginal_json_path = resolve_inference_param_paths(
        args,
    )
    rows = load_case_study_rows(args.case_csv)
    formulas = load_case_precursor_formulas(precursor_table_path)
    duplicate_indices = [
        row.row_index
        for row in rows
        if sum(item.row_index == row.row_index for item in rows) > 1
    ]
    if duplicate_indices:
        raise ValueError(
            "Case-study row indices must be unique. Duplicates include "
            f"{sorted(set(duplicate_indices))[:5]}"
        )
    config = load_inference_config(checkpoint, model_config_path)
    if args.extend_gt_precursor_labels:
        formulas, extended_labels = extend_precursor_formulas_with_gt(
            formulas,
            rows,
        )
        if extended_labels:
            print(
                "Extended precursor labels with missing case-study "
                f"gt_precursors: {', '.join(extended_labels)}",
                flush=True,
            )
    dataset = CaseStudyDataset(
        rows=rows,
        precursor_formulas=formulas,
        max_precursors=max_precursors,
        include_precursor_library=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=dataset.collate_fn,
    )
    schedule_config = load_inference_schedule_config(
        checkpoint,
        schedule_config_path,
    )
    resolved_num_backward_steps = resolve_num_backward_steps(
        args.num_backward_steps,
        num_steps,
    )
    model = build_model_from_config(config).to(device)
    load_model_state_dict(
        model,
        checkpoint["model"],
        allow_nonstrict_load=args.allow_nonstrict_load,
        label="case_study_inference_model",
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
    write_case_study_jsonl(
        model=model,
        loader=loader,
        rows_by_index={row.row_index: row for row in rows},
        scheduler=scheduler,
        marginal=marginal,
        sampling_config=sampling_config,
        formulas=formulas,
        output_path=args.output_path,
        sample_times=sample_times,
        device=device,
        ranked_csv_path=args.ranked_csv_path,
        topk=args.ranked_topk,
        show_progress=not args.scilence,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
