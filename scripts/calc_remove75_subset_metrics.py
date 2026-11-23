from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from matretrodiff.evaluation.metrics import rank_repeated_sample_rows


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = (
    ROOT / "resources/predictions/remove75/retro/element/prediction.zip"
)
DEFAULT_SPLIT = ROOT / "resources/splits/retro/retro_split.csv"
DEFAULT_FILTERED_SPLIT = (
    ROOT
    / "resources/splits/remove75/retro/retro_split_zero_shot_remove75.csv"
)
DEFAULT_PROTOCOL = ROOT / "resources/splits/remove75/retro/remove75_protocol.json"
DEFAULT_OUTPUT = (
    ROOT / "inference/remove75/retro/element/remove75_subset_metrics.json"
)
SEEDS = tuple(range(7, 12))
SUBSETS = ("all_train_unseen", "explicit_holdout")
TOP_K = (1, 3, 5, 10, 20)
METRICS = tuple(f"combo_{rank}" for rank in TOP_K) + (
    "mrr_at_20",
    "mrr_full",
    "duplicate_rate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recalculate drop-invalid metrics for the remove-75 test subsets "
            "from the released prediction archive or seed sample files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help=(
            "Prediction ZIP archive, or a directory containing "
            "seed<seed>/samples.jsonl files."
        ),
    )
    parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--filtered-split-csv",
        type=Path,
        default=DEFAULT_FILTERED_SPLIT,
        help="The remove-75 split used to identify retained training labels.",
    )
    parser.add_argument(
        "--protocol-json",
        type=Path,
        default=DEFAULT_PROTOCOL,
        help="Protocol JSON containing the selected 75 precursor IDs.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_precursor_ids(value: str) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                int(item.strip())
                for item in str(value).replace(";", ",").split(",")
                if item.strip()
            }
        )
    )


def build_test_membership(
    split_csv: Path,
    filtered_split_csv: Path,
    protocol_json: Path,
) -> tuple[dict[int, dict[str, object]], dict[str, set[tuple[int, ...]]]]:
    source_rows = read_csv_rows(split_csv)
    filtered_rows = read_csv_rows(filtered_split_csv)
    protocol = json.loads(protocol_json.read_text(encoding="utf-8-sig"))
    held_out_ids = {
        int(value) for value in protocol["remove75"]["held_out_ids"]
    }
    retained_train_ids = {
        precursor_id
        for row in filtered_rows
        if row["type"] == "train"
        for precursor_id in parse_precursor_ids(row["precursor_ids"])
    }

    membership: dict[int, dict[str, object]] = {}
    solutions_by_formula: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    for source_index, row in enumerate(source_rows):
        if row["type"] != "test":
            continue
        raw_ids = parse_precursor_ids(row["precursor_ids"])
        membership[source_index] = {
            "target_formula": row["target"],
            "ground_truth": tuple(precursor_id + 1 for precursor_id in raw_ids),
            "all_train_unseen": any(
                precursor_id not in retained_train_ids
                for precursor_id in raw_ids
            ),
            "explicit_holdout": any(
                precursor_id in held_out_ids for precursor_id in raw_ids
            ),
        }
        solutions_by_formula[row["target"]].add(
            tuple(sorted(precursor_id + 1 for precursor_id in raw_ids))
        )

    if len(membership) != 2558:
        raise ValueError(
            f"Expected 2,558 Retro test rows, found {len(membership)}."
        )
    subset_counts = {
        subset: sum(bool(row[subset]) for row in membership.values())
        for subset in SUBSETS
    }
    expected_counts = {"all_train_unseen": 176, "explicit_holdout": 165}
    if subset_counts != expected_counts:
        raise ValueError(
            f"Remove-75 subset counts differ from the released protocol: "
            f"{subset_counts} != {expected_counts}."
        )
    if len(filtered_rows) == 0:
        raise ValueError(f"No rows found in filtered split: {filtered_split_csv}")
    return membership, solutions_by_formula


def open_seed_samples(
    predictions: Path,
    seed: int,
    stack: ExitStack,
):
    member = f"seed{seed}/samples.jsonl"
    if predictions.is_dir():
        sample_path = predictions / f"seed{seed}" / "samples.jsonl"
        return stack.enter_context(sample_path.open("r", encoding="utf-8-sig"))
    archive = stack.enter_context(ZipFile(predictions))
    return stack.enter_context(archive.open(member, "r"))


def evaluate_seed(
    stream,
    membership: dict[int, dict[str, object]],
    solutions_by_formula: dict[str, set[tuple[int, ...]]],
    seed: int,
) -> tuple[dict[str, dict[str, float | int]], int]:
    accumulators = {
        subset: {
            "rows": 0,
            "duplicate_draws": 0,
            "hits": [0] * 20,
            "rr20": 0.0,
            "rrfull": 0.0,
        }
        for subset in SUBSETS
    }
    seen_rows: set[int] = set()
    sample_times: int | None = None

    for line_number, line in enumerate(stream, start=1):
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if not line.strip():
            continue
        record = json.loads(line)
        row_index = int(record["row_index"])
        if row_index in seen_rows or row_index not in membership:
            raise ValueError(
                f"Seed {seed}, line {line_number}: duplicate or unknown "
                f"test row index {row_index}."
            )
        seen_rows.add(row_index)
        expected = membership[row_index]
        target_formula = str(record["target_formula"])
        if target_formula != expected["target_formula"]:
            raise ValueError(
                f"Seed {seed}, row {row_index}: target formula does not "
                "match the released Retro test split."
            )
        ground_truth = tuple(
            sorted(
                {
                    int(value)
                    for value in record["ground_truth"]["indices"]
                    if int(value) != 0
                }
            )
        )
        if ground_truth != expected["ground_truth"]:
            raise ValueError(
                f"Seed {seed}, row {row_index}: ground truth does not "
                "match the released Retro test split."
            )

        samples = record["samples"]
        if sample_times is None:
            sample_times = len(samples)
            if sample_times == 0:
                raise ValueError(f"Seed {seed} has rows with no sampled draws.")
        elif len(samples) != sample_times:
            raise ValueError(
                f"Seed {seed}, row {row_index}: inconsistent sample count."
            )
        slots = len(record["ground_truth"]["indices"])
        sample_indices = []
        duplicate_draws = 0
        for sample in samples:
            indices = [int(value) for value in sample["indices"]]
            if len(indices) != slots:
                raise ValueError(
                    f"Seed {seed}, row {row_index}: sample width differs "
                    "from ground truth."
                )
            non_empty = [value for value in indices if value != 0]
            duplicate_draws += int(len(non_empty) != len(set(non_empty)))
            sample_indices.append(indices)

        ranked = rank_repeated_sample_rows([sample_indices])[0]
        valid_solutions = solutions_by_formula[target_formula]
        rank = next(
            (
                rank_index
                for rank_index, candidate in enumerate(ranked, start=1)
                if candidate["indices"] in valid_solutions
            ),
            None,
        )
        for subset in SUBSETS:
            if not expected[subset]:
                continue
            stats = accumulators[subset]
            stats["rows"] += 1
            stats["duplicate_draws"] += duplicate_draws
            if rank is None:
                continue
            stats["rrfull"] += 1.0 / rank
            if rank <= 20:
                stats["rr20"] += 1.0 / rank
                for top_k in range(rank, 21):
                    stats["hits"][top_k - 1] += 1

    if seen_rows != set(membership):
        missing = sorted(set(membership) - seen_rows)
        raise ValueError(
            f"Seed {seed}: expected all 2,558 test rows; "
            f"missing {len(missing)} (first indices: {missing[:5]})."
        )
    if sample_times is None:
        raise ValueError(f"Seed {seed}: no prediction records found.")

    result: dict[str, dict[str, float | int]] = {}
    for subset, stats in accumulators.items():
        rows = int(stats["rows"])
        metrics: dict[str, float | int] = {"rows": rows}
        for top_k in TOP_K:
            metrics[f"combo_{top_k}"] = (
                100.0 * stats["hits"][top_k - 1] / rows
            )
        metrics["mrr_at_20"] = float(stats["rr20"]) / rows
        metrics["mrr_full"] = float(stats["rrfull"]) / rows
        metrics["duplicate_draws"] = int(stats["duplicate_draws"])
        metrics["raw_draws"] = rows * sample_times
        metrics["duplicate_rate"] = (
            100.0 * int(stats["duplicate_draws"]) / (rows * sample_times)
        )
        result[subset] = metrics
    return result, sample_times


def summarize(results: dict[str, dict[str, dict[str, float | int]]]):
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for subset in SUBSETS:
        summary[subset] = {}
        for metric in METRICS:
            values = [float(run[subset][metric]) for run in results.values()]
            summary[subset][metric] = {
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values),
            }
    return summary


def main() -> int:
    args = parse_args()
    membership, solutions_by_formula = build_test_membership(
        args.split_csv,
        args.filtered_split_csv,
        args.protocol_json,
    )
    if not args.predictions.exists():
        raise FileNotFoundError(args.predictions)

    results: dict[str, dict[str, dict[str, float | int]]] = {}
    sample_counts: set[int] = set()
    for seed in SEEDS:
        with ExitStack() as stack:
            stream = open_seed_samples(args.predictions, seed, stack)
            results[str(seed)], sample_times = evaluate_seed(
                stream,
                membership,
                solutions_by_formula,
                seed,
            )
        sample_counts.add(sample_times)
        print(f"Scored remove-75 seed {seed} ({sample_times} draws per row).")
    if len(sample_counts) != 1:
        raise ValueError(
            f"Seeds have different sample counts: {sorted(sample_counts)}"
        )

    payload = {
        "dataset": "retro",
        "model": "element",
        "seeds": list(SEEDS),
        "sample_times": sample_counts.pop(),
        "sample_post_process": "drop_invalid",
        "subset_definitions": {
            "all_train_unseen": (
                "Test reactions containing at least one precursor absent "
                "from the retained remove-75 training labels."
            ),
            "explicit_holdout": (
                "Test reactions containing at least one of the 75 precursor "
                "IDs selected by remove75_protocol.json."
            ),
        },
        "results": results,
        "summary": summarize(results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote subset metrics to {args.output}")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
