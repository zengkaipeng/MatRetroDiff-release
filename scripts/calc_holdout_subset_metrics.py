from __future__ import annotations

import argparse
import ast
import csv
import json
import statistics
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from matretrodiff.evaluation.metrics import rank_repeated_sample_rows


SUBSETS = ("train_label_unseen", "holdout_precursor_involved")
TOP_K = (1, 3, 5, 10, 20)
METRICS = tuple(f"combo_{rank}" for rank in TOP_K) + (
    "mrr_at_20",
    "mrr_full",
    "duplicate_rate",
)
HOLDOUT_KEYS = {
    "held_out_ids",
    "heldout_ids",
    "holdout_ids",
    "removed_ids",
    "remove_ids",
    "precursor_ids",
}


@dataclass(frozen=True)
class ResultSource:
    name: str
    path: Path
    member: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate drop-invalid metrics for reactions involving held-out "
            "precursor IDs and precursors absent from retained training data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--holdout-ids-json", type=Path, required=True)
    parser.add_argument(
        "--holdout-ids-key",
        default=None,
        help=(
            "Optional dot-separated key path to the ID list in the JSON. "
            "Without it, a single recognized holdout-ID list is detected."
        ),
    )
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="ZIP archive, directory, or samples.jsonl file(s) to score.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type-column", default="type")
    parser.add_argument("--test-split-value", default="test")
    parser.add_argument("--train-split-value", default="train")
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--precursor-column", default="precursor_ids")
    parser.add_argument(
        "--row-index-column",
        default=None,
        help=(
            "Optional test-CSV column matching sample row_index. Otherwise, "
            "the row's zero-based position in the CSV is used."
        ),
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_ids(value: object) -> frozenset[int]:
    if isinstance(value, (list, tuple, set)):
        return frozenset(int(item) for item in value)
    if value is None or not str(value).strip():
        return frozenset()
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = [part.strip() for part in text.replace(";", ",").split(",")]
    if isinstance(parsed, (list, tuple, set)):
        return frozenset(int(item) for item in parsed)
    return frozenset({int(parsed)})


def find_holdout_id_lists(value: object, path: tuple[str, ...] = ()):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = (*path, str(key))
            if str(key).casefold() in HOLDOUT_KEYS and isinstance(
                child,
                list,
            ):
                found.append((child_path, child))
            else:
                found.extend(find_holdout_id_lists(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(find_holdout_id_lists(child, (*path, str(index))))
    return found


def load_holdout_ids(path: Path, key_path: str | None) -> frozenset[int]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if key_path is not None:
        value = payload
        for key in key_path.split("."):
            value = value[key]
        ids = parse_ids(value)
    elif isinstance(payload, list):
        ids = parse_ids(payload)
    else:
        matches = find_holdout_id_lists(payload)
        if len(matches) != 1:
            paths = [".".join(keys) for keys, _values in matches]
            raise ValueError(
                "Could not identify one holdout-ID list in the JSON. "
                "Pass --holdout-ids-key; recognized lists: "
                f"{paths}"
            )
        ids = parse_ids(matches[0][1])
    if not ids:
        raise ValueError(f"No holdout IDs found in {path}.")
    return ids


def selected_rows(
    rows: list[dict[str, str]],
    type_column: str,
    split_value: str,
) -> list[tuple[int, dict[str, str]]]:
    selected = []
    for row_index, row in enumerate(rows):
        if (
            type_column in row
            and row[type_column].strip().casefold() != split_value.casefold()
        ):
            continue
        selected.append((row_index, row))
    return selected


def build_test_rows(args: argparse.Namespace, holdout_ids: frozenset[int]):
    test_rows = selected_rows(
        read_csv_rows(args.test_csv),
        args.type_column,
        args.test_split_value,
    )
    train_rows = selected_rows(
        read_csv_rows(args.train_csv),
        args.type_column,
        args.train_split_value,
    )
    retained_train_ids = frozenset(
        precursor_id
        for _row_index, row in train_rows
        for precursor_id in parse_ids(row[args.precursor_column])
    )

    rows: dict[int, dict[str, object]] = {}
    for source_index, row in test_rows:
        row_index = (
            int(row[args.row_index_column])
            if args.row_index_column is not None
            else source_index
        )
        if row_index in rows:
            raise ValueError(f"Duplicate test row index {row_index} in CSV.")
        precursor_ids = parse_ids(row[args.precursor_column])
        rows[row_index] = {
            "target_formula": str(row[args.target_column]),
            "precursor_ids": precursor_ids,
            "train_label_unseen": bool(precursor_ids - retained_train_ids),
            "holdout_precursor_involved": bool(precursor_ids & holdout_ids),
        }
    if not rows:
        raise ValueError("No test rows were selected from --test-csv.")
    counts = {
        subset: sum(bool(row[subset]) for row in rows.values())
        for subset in SUBSETS
    }
    return rows, counts


def run_name(path: str) -> str:
    parts = PurePosixPath(path.replace("\\", "/")).parts
    seed_name = next(
        (part for part in reversed(parts[:-1]) if part.casefold().startswith("seed")),
        None,
    )
    return seed_name or PurePosixPath(path).parent.name or "run"


def run_sort_key(source: ResultSource):
    name = source.name.casefold()
    if name.startswith("seed") and name[4:].isdigit():
        return (0, int(name[4:]))
    return (1, name)


def discover_results(path: Path) -> list[ResultSource]:
    if path.is_file() and path.suffix.casefold() == ".zip":
        with ZipFile(path) as archive:
            members = sorted(
                name
                for name in archive.namelist()
                if PurePosixPath(name.replace("\\", "/")).name == "samples.jsonl"
            )
        sources = [ResultSource(run_name(member), path, member) for member in members]
    elif path.is_dir():
        sample_files = sorted(path.rglob("samples.jsonl"))
        sources = [ResultSource(run_name(sample.as_posix()), sample) for sample in sample_files]
    elif path.is_file():
        sources = [ResultSource(path.parent.name or path.stem, path)]
    else:
        raise FileNotFoundError(path)
    if not sources:
        raise ValueError(f"No samples.jsonl results found under {path}.")
    names = [source.name for source in sources]
    if len(set(names)) != len(names):
        raise ValueError(
            f"Result run names are not unique: {names}. Pass a narrower --results path."
        )
    return sorted(sources, key=run_sort_key)


def open_records(source: ResultSource, stack: ExitStack):
    if source.member is not None:
        archive = stack.enter_context(ZipFile(source.path))
        return stack.enter_context(archive.open(source.member, "r"))
    return stack.enter_context(source.path.open("r", encoding="utf-8-sig"))


def iter_records(stream):
    for line_number, line in enumerate(stream, start=1):
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if line.strip():
            yield line_number, json.loads(line)


def normalized_ground_truth(record: dict) -> tuple[int, ...]:
    indices = record["ground_truth"]["indices"]
    return tuple(sorted({int(value) for value in indices if int(value) != 0}))


def build_ground_truth_index(
    source: ResultSource,
    test_rows: dict[int, dict[str, object]],
):
    ground_truth_by_row = {}
    solutions_by_formula: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    with ExitStack() as stack:
        for line_number, record in iter_records(open_records(source, stack)):
            row_index = int(record["row_index"])
            if row_index not in test_rows or row_index in ground_truth_by_row:
                raise ValueError(
                    f"{source.name}, line {line_number}: unknown or duplicate "
                    f"row_index={row_index}."
                )
            expected = test_rows[row_index]
            formula = str(record["target_formula"])
            if formula != expected["target_formula"]:
                raise ValueError(
                    f"{source.name}, row {row_index}: target formula differs "
                    "from --test-csv."
                )
            truth = normalized_ground_truth(record)
            ground_truth_by_row[row_index] = truth
            solutions_by_formula[formula].add(truth)
    if set(ground_truth_by_row) != set(test_rows):
        missing = sorted(set(test_rows) - set(ground_truth_by_row))
        raise ValueError(
            f"{source.name}: sample rows do not cover --test-csv; "
            f"missing {len(missing)} (first indices: {missing[:5]})."
        )
    return ground_truth_by_row, solutions_by_formula


def evaluate_run(
    source: ResultSource,
    test_rows: dict[int, dict[str, object]],
    ground_truth_by_row: dict[int, tuple[int, ...]],
    solutions_by_formula: dict[str, set[tuple[int, ...]]],
):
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
    sample_times = None
    with ExitStack() as stack:
        for line_number, record in iter_records(open_records(source, stack)):
            row_index = int(record["row_index"])
            if row_index not in test_rows or row_index in seen_rows:
                raise ValueError(
                    f"{source.name}, line {line_number}: unknown or duplicate "
                    f"row_index={row_index}."
                )
            seen_rows.add(row_index)
            expected = test_rows[row_index]
            formula = str(record["target_formula"])
            if formula != expected["target_formula"]:
                raise ValueError(
                    f"{source.name}, row {row_index}: target formula differs "
                    "from --test-csv."
                )
            if normalized_ground_truth(record) != ground_truth_by_row[row_index]:
                raise ValueError(
                    f"{source.name}, row {row_index}: ground truth differs "
                    "from the reference run."
                )

            samples = record["samples"]
            if sample_times is None:
                sample_times = len(samples)
            elif len(samples) != sample_times:
                raise ValueError(f"{source.name}, row {row_index}: sample count differs.")
            if not samples:
                raise ValueError(f"{source.name}, row {row_index}: no sampled draws.")
            sample_rows = []
            duplicate_draws = 0
            for sample in samples:
                indices = [int(value) for value in sample["indices"]]
                non_empty = [value for value in indices if value != 0]
                duplicate_draws += int(len(non_empty) != len(set(non_empty)))
                sample_rows.append(indices)

            ranked = rank_repeated_sample_rows([sample_rows])[0]
            valid_solutions = solutions_by_formula[formula]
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
    if seen_rows != set(test_rows):
        missing = sorted(set(test_rows) - seen_rows)
        raise ValueError(
            f"{source.name}: sample rows do not cover --test-csv; "
            f"missing {len(missing)} (first indices: {missing[:5]})."
        )

    result = {}
    for subset, stats in accumulators.items():
        rows = int(stats["rows"])
        metrics = {"rows": rows}
        if rows == 0:
            metrics.update({metric: None for metric in METRICS})
            metrics["duplicate_draws"] = 0
            metrics["raw_draws"] = 0
            result[subset] = metrics
            continue
        for top_k in TOP_K:
            metrics[f"combo_{top_k}"] = 100.0 * stats["hits"][top_k - 1] / rows
        metrics["mrr_at_20"] = float(stats["rr20"]) / rows
        metrics["mrr_full"] = float(stats["rrfull"]) / rows
        metrics["duplicate_draws"] = int(stats["duplicate_draws"])
        metrics["raw_draws"] = rows * sample_times
        metrics["duplicate_rate"] = (
            100.0 * int(stats["duplicate_draws"]) / (rows * sample_times)
        )
        result[subset] = metrics
    return result, sample_times


def summarize(
    results: dict[str, dict[str, dict[str, float | int | None]]],
):
    summary = {}
    for subset in SUBSETS:
        summary[subset] = {}
        for metric in METRICS:
            values = [
                float(run[subset][metric])
                for run in results.values()
                if run[subset][metric] is not None
            ]
            summary[subset][metric] = {
                "mean": statistics.mean(values) if values else None,
                "sd": statistics.stdev(values) if len(values) > 1 else None,
            }
    return summary


def main() -> int:
    args = parse_args()
    holdout_ids = load_holdout_ids(args.holdout_ids_json, args.holdout_ids_key)
    test_rows, subset_counts = build_test_rows(args, holdout_ids)
    result_sources = discover_results(args.results)
    ground_truth_by_row, solutions_by_formula = build_ground_truth_index(
        result_sources[0],
        test_rows,
    )

    results = {}
    sample_counts = set()
    for source in result_sources:
        results[source.name], sample_times = evaluate_run(
            source,
            test_rows,
            ground_truth_by_row,
            solutions_by_formula,
        )
        sample_counts.add(sample_times)
        print(f"Scored {source.name} ({sample_times} draws per row).")
    if len(sample_counts) != 1:
        raise ValueError(f"Runs have different sample counts: {sorted(sample_counts)}")

    payload = {
        "sample_post_process": "drop_invalid",
        "sample_times": sample_counts.pop(),
        "runs": list(results),
        "holdout_id_count": len(holdout_ids),
        "test_row_count": len(test_rows),
        "subset_counts": subset_counts,
        "inputs": {
            "holdout_ids_json": args.holdout_ids_json.name,
            "test_csv": args.test_csv.name,
            "train_csv": args.train_csv.name,
            "results": args.results.name,
        },
        "results_by_run": results,
        "summary": summarize(results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote subset metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
