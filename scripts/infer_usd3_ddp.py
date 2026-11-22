from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from infer_usd3 import build_arg_parser, load_checkpoint
from matretrodiff.data import MaterialDiffusionDataset
from matretrodiff.diffusion import DiscreteUSD3Scheduler
from matretrodiff.evaluation.records import load_sample_rows, sample_to_record
from matretrodiff.evaluation.repeated_sampling import (
    default_metrics_path,
    metrics_from_sample_rows,
    resolve_sample_times_from_rows,
    resolve_store_points,
    resolve_top_k,
    validate_sample_rows,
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
from matretrodiff.runtime import build_marginal
from matretrodiff.sampling import (
    USD3SamplingConfig,
    USD3StaticSamplingCache,
    sample_usd3_batch_repeated,
)
from matretrodiff.training import (
    DistributedEvalSampler,
    cleanup_distributed,
    distributed_barrier,
    init_distributed_from_env,
)
from matretrodiff.training.checkpoint import load_model_state_dict
from matretrodiff.training.train_state import (
    effective_num_backward_steps,
    resolve_num_backward_steps,
)
from matretrodiff.utils.progress import progress_iter


def parse_args() -> argparse.Namespace:
    parser = build_arg_parser(
        description=(
            "Run row-sharded USD3 set diffusion inference with torchrun."
        ),
    )
    parser.add_argument(
        "--ddp-temp-dir",
        type=Path,
        default=None,
        help=(
            "Directory for per-rank temporary JSONL shards. Defaults to a "
            "sibling directory named '<output stem>_ddp_parts'."
        ),
    )
    parser.add_argument(
        "--keep-rank-files",
        action="store_true",
        help="Keep per-rank temporary JSONL shards after rank-0 merge.",
    )
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        type=int,
        default=-1,
        help="Local rank supplied by torchrun when present.",
    )
    return parser.parse_args()


@torch.inference_mode()
def write_rank_samples_jsonl(
    model,
    loader: DataLoader,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    sampling_config: USD3SamplingConfig,
    formulas: list[str],
    output_path: Path,
    sample_times: int,
    device: torch.device,
    show_progress: bool,
    desc: str,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    static_cache = USD3StaticSamplingCache()
    rows_written = 0
    with output_path.open("w", encoding="utf-8") as f:
        for batch in progress_iter(loader, show_progress, desc):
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
                f.write(json.dumps(record, ensure_ascii=False))
                f.write("\n")
                rows_written += 1
    return rows_written


def read_shard_records(shard_paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    seen: set[int] = set()
    for path in shard_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing rank shard: {path}")
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                text = line.strip()
                if not text:
                    continue
                record = json.loads(text)
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{line_no}: expected object.")
                row_index = int(record.get("row_index"))
                if row_index in seen:
                    raise ValueError(f"Duplicate row_index={row_index}.")
                seen.add(row_index)
                records.append(record)
    records.sort(key=lambda item: int(item["row_index"]))
    return records


def merge_rank_samples(
    shard_paths: list[Path],
    output_path: Path,
    expected_rows: int,
) -> None:
    records = read_shard_records(shard_paths)
    if len(records) != int(expected_rows):
        raise ValueError(
            "Merged row count mismatch: "
            f"{len(records)} != {int(expected_rows)}"
        )
    row_indices = [int(record["row_index"]) for record in records]
    if row_indices != sorted(row_indices):
        raise RuntimeError("Internal error: records were not sorted.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False))
            f.write("\n")


def write_merged_metrics(
    samples_path: Path,
    metrics_path: Path,
    sample_times: int,
    store_gap: int,
    topk: int,
    num_steps: int,
    num_backward_steps: int,
    time_mode: str,
    world_size: int,
    shard_paths: list[Path],
) -> None:
    target_rows, target_formulas, sample_rows = load_sample_rows(samples_path)
    resolved_sample_times = resolve_sample_times_from_rows(
        sample_times,
        sample_rows,
    )
    validate_sample_rows(target_rows, sample_rows, resolved_sample_times)
    store_points = resolve_store_points(resolved_sample_times, store_gap)
    top_k = resolve_top_k(topk)
    metrics = metrics_from_sample_rows(
        target_rows=target_rows,
        target_formulas=target_formulas,
        sample_rows=sample_rows,
        sample_times=resolved_sample_times,
        store_gap=store_gap,
        store_points=store_points,
        top_k=top_k,
        num_steps=num_steps,
        num_backward_steps=num_backward_steps,
        extra={
            "time_mode": time_mode,
            "num_rows": int(len(target_rows)),
            "ddp_world_size": int(world_size),
            "ddp_shards": [str(path) for path in shard_paths],
            "source_samples_path": str(samples_path),
        },
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def rank_shard_path(temp_dir: Path, rank: int) -> Path:
    return temp_dir / f"samples.rank{int(rank)}.jsonl"


def main() -> int:
    args = parse_args()
    device, is_main = init_distributed_from_env(args)
    rank = int(args.rank)
    world_size = int(args.world_size)
    try:
        sample_times = resolve_sample_times(args)
        resolve_store_points(sample_times, args.store_gap)
        resolve_top_k(args.topk)
        metrics_path = (
            args.metrics_path
            if args.metrics_path is not None
            else default_metrics_path(args.output_path)
        )
        temp_dir = (
            args.ddp_temp_dir
            if args.ddp_temp_dir is not None
            else args.output_path.parent / f"{args.output_path.stem}_ddp_parts"
        )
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
        sampler = DistributedEvalSampler(dataset)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=sampler,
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
        shard_path = rank_shard_path(temp_dir, rank)
        rows_written = write_rank_samples_jsonl(
            model=model,
            loader=loader,
            scheduler=scheduler,
            marginal=marginal,
            sampling_config=sampling_config,
            formulas=formulas,
            output_path=shard_path,
            sample_times=sample_times,
            device=device,
            show_progress=is_main and not args.scilence,
            desc=f"infer rank {rank}",
        )
        print(
            json.dumps(
                {
                    "rank": rank,
                    "rows_written": rows_written,
                    "shard_path": str(shard_path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        distributed_barrier()
        if is_main:
            shard_paths = [
                rank_shard_path(temp_dir, shard_rank)
                for shard_rank in range(world_size)
            ]
            merge_rank_samples(
                shard_paths=shard_paths,
                output_path=args.output_path,
                expected_rows=len(dataset),
            )
            write_merged_metrics(
                samples_path=args.output_path,
                metrics_path=metrics_path,
                sample_times=sample_times,
                store_gap=args.store_gap,
                topk=args.topk,
                num_steps=num_steps,
                num_backward_steps=infer_num_backward_steps,
                time_mode=scheduler.time_mode,
                world_size=world_size,
                shard_paths=shard_paths,
            )
            if not args.keep_rank_files:
                for path in shard_paths:
                    path.unlink(missing_ok=True)
                try:
                    temp_dir.rmdir()
                except OSError:
                    pass
        distributed_barrier()
    finally:
        cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
