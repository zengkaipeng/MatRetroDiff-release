from __future__ import annotations

import argparse
import csv
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether multi-inference results were launched before their "
            "referenced checkpoint files finished being written."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        action="append",
        required=True,
        help=(
            "Inference result root or a specific result folder. Can be passed "
            "multiple times."
        ),
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        action="append",
        required=True,
        help=(
            "Checkpoint/run root used to resolve manifest checkpoint paths. "
            "Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--time-margin-sec",
        type=float,
        default=0.0,
        help=(
            "Allow this many seconds of clock/filesystem timestamp margin. "
            "A result is risky when manifest mtime + margin is older than "
            "checkpoint mtime."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of text lines.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def dt_from_mtime(path: Path) -> str:
    return datetime.fromtimestamp(
        path.stat().st_mtime,
        tz=timezone.utc,
    ).isoformat()


def manifest_paths(result_dirs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for root in result_dirs:
        if root.is_file() and root.name == "manifest.json":
            paths.append(root)
        elif (root / "manifest.json").is_file():
            paths.append(root / "manifest.json")
        elif root.exists():
            paths.extend(sorted(root.rglob("manifest.json")))
    return sorted(set(paths))


def resolve_result_path(raw: Any, manifest_path: Path) -> Path | None:
    if raw is None:
        return None
    path = Path(str(raw))
    candidates = [path]
    if not path.is_absolute():
        candidates.append(manifest_path.parent / path)
        candidates.append(manifest_path.parent / path.name)
    else:
        candidates.append(manifest_path.parent / path.name)
    for candidate in unique_paths(candidates):
        if candidate.exists():
            return candidate
    return path


def count_complete_sample_rows(
    samples_path: Path,
    sample_times: int,
) -> tuple[int, str | None]:
    rows = 0
    try:
        with samples_path.open("r", encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    return rows, f"line {lineno} is not a JSON object"
                samples = record.get("samples")
                if not isinstance(samples, list):
                    return rows, f"line {lineno} has no samples list"
                if len(samples) < int(sample_times):
                    return (
                        rows,
                        f"line {lineno} has {len(samples)} samples, "
                        f"expected at least {int(sample_times)}",
                    )
                rows += 1
    except FileNotFoundError:
        return 0, f"missing samples file: {samples_path}"
    except (OSError, json.JSONDecodeError) as exc:
        return rows, str(exc)
    return rows, None


def command_tokens(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, str):
        return shlex.split(raw)
    return []


def command_arg(tokens: list[str], name: str) -> str | None:
    prefix = name + "="
    for idx, token in enumerate(tokens):
        if token == name and idx + 1 < len(tokens):
            return tokens[idx + 1]
        if token.startswith(prefix):
            return token[len(prefix):]
    return None


def infer_split_csv_path(
    data_dir: Path,
    dataset: str | None,
    split_csv: Path | None,
    precursor_id_json: Path | None,
) -> Path | None:
    if (split_csv is None) != (precursor_id_json is None):
        return None
    if split_csv is not None:
        return Path(split_csv)
    if dataset is not None:
        return Path(data_dir) / f"{dataset}_split.csv"
    pairs = []
    for path in sorted(Path(data_dir).glob("*_split.csv")):
        prefix = path.name[:-len("_split.csv")]
        id_path = Path(data_dir) / f"{prefix}_precursor_id.json"
        if id_path.exists():
            pairs.append(path)
    if len(pairs) == 1:
        return pairs[0]
    return None


def expected_rows_from_manifest(manifest: dict[str, Any]) -> int | None:
    tokens = command_tokens(manifest.get("command"))
    dataset = command_arg(tokens, "--dataset")
    if dataset is None and manifest.get("dataset") is not None:
        dataset = str(manifest["dataset"])
    split = command_arg(tokens, "--split") or str(manifest.get("split", "test"))
    data_dir = Path(command_arg(tokens, "--data-dir") or "dataset")
    split_csv_arg = command_arg(tokens, "--split-csv")
    precursor_id_json_arg = command_arg(tokens, "--precursor-id-json")
    split_path = infer_split_csv_path(
        data_dir=data_dir,
        dataset=dataset,
        split_csv=Path(split_csv_arg) if split_csv_arg is not None else None,
        precursor_id_json=(
            Path(precursor_id_json_arg)
            if precursor_id_json_arg is not None
            else None
        ),
    )
    if split_path is None or not split_path.exists():
        return None
    rows = 0
    try:
        with split_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("type") == split:
                    rows += 1
    except OSError:
        return None
    return rows


def result_completeness(
    manifest: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    samples_path = resolve_result_path(manifest.get("output_path"), manifest_path)
    metrics_path = resolve_result_path(manifest.get("metrics_path"), manifest_path)
    if samples_path is None and metrics_path is None:
        return {"complete": None, "reason": "manifest has no result paths"}
    if samples_path is None:
        return {"complete": False, "reason": "manifest has no output_path"}
    if metrics_path is None:
        return {"complete": False, "reason": "manifest has no metrics_path"}
    if not metrics_path.exists():
        return {
            "complete": False,
            "samples_path": str(samples_path),
            "metrics_path": str(metrics_path),
            "reason": "missing metrics file",
        }
    try:
        metrics = load_json(metrics_path)
    except Exception as exc:  # noqa: BLE001 - report and continue.
        return {
            "complete": False,
            "samples_path": str(samples_path),
            "metrics_path": str(metrics_path),
            "reason": f"bad metrics file: {exc}",
        }
    sample_times = int(manifest.get("sample_times", metrics.get("sample_times", 0)))
    if sample_times <= 0:
        return {
            "complete": False,
            "samples_path": str(samples_path),
            "metrics_path": str(metrics_path),
            "reason": "missing sample_times",
        }
    rows, error = count_complete_sample_rows(samples_path, sample_times)
    if error is not None:
        return {
            "complete": False,
            "samples_path": str(samples_path),
            "metrics_path": str(metrics_path),
            "sample_rows": rows,
            "reason": error,
        }
    expected_rows = metrics.get("num_rows", expected_rows_from_manifest(manifest))
    if expected_rows is None:
        return {
            "complete": False,
            "samples_path": str(samples_path),
            "metrics_path": str(metrics_path),
            "sample_rows": rows,
            "reason": (
                "cannot infer expected row count from metrics num_rows or "
                "manifest inference command"
            ),
        }
    if rows != int(expected_rows):
        return {
            "complete": False,
            "samples_path": str(samples_path),
            "metrics_path": str(metrics_path),
            "sample_rows": rows,
            "expected_rows": int(expected_rows),
            "reason": "sample row count does not match metrics num_rows",
        }
    return {
        "complete": True,
        "samples_path": str(samples_path),
        "metrics_path": str(metrics_path),
        "sample_rows": rows,
        "expected_rows": int(expected_rows),
        "sample_times": sample_times,
    }


def unique_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def suffix_after_marker(path: Path, markers: set[str]) -> Path | None:
    parts = path.parts
    for idx, part in enumerate(parts):
        if part in markers and idx + 1 < len(parts):
            return Path(*parts[idx + 1:])
    return None


def root_relative_candidates(raw: str, roots: list[Path]) -> list[Path]:
    raw_path = Path(raw)
    candidates = [raw_path]
    markers = {"runs", "outputs"} | {root.name for root in roots if root.name}
    suffix = suffix_after_marker(raw_path, markers)

    for root in roots:
        if raw_path.is_absolute():
            if suffix is not None:
                candidates.append(root / suffix)
        else:
            candidates.append(root / raw_path)
            if suffix is not None:
                candidates.append(root / suffix)
    return unique_paths(candidates)


def run_dir_candidates(raw: str, ckpt_dirs: list[Path]) -> list[Path]:
    return root_relative_candidates(raw, ckpt_dirs)


def checkpoint_candidates(
    raw_checkpoint: str,
    raw_run_dir: str | None,
    ckpt_dirs: list[Path],
) -> list[Path]:
    raw_path = Path(raw_checkpoint)
    candidates = root_relative_candidates(raw_checkpoint, ckpt_dirs)
    if raw_run_dir is not None:
        raw_run_path = Path(raw_run_dir)
        for run_dir in run_dir_candidates(raw_run_dir, ckpt_dirs):
            candidates.append(run_dir / raw_path.name)
        for root in ckpt_dirs:
            if root.name == raw_run_path.name or (root / "training_log.json").is_file():
                candidates.append(root / raw_path.name)
    return unique_paths(candidates)


def raw_checkpoint_value(manifest: dict[str, Any]) -> Any:
    raw = manifest.get("checkpoint")
    if raw is not None:
        return raw
    selection = manifest.get("selection")
    if isinstance(selection, dict):
        return selection.get("checkpoint")
    return None


def resolve_checkpoint(
    manifest: dict[str, Any],
    ckpt_dirs: list[Path],
) -> Path | None:
    raw = raw_checkpoint_value(manifest)
    if raw is None:
        return None
    raw_run_dir = manifest.get("run_dir")
    for candidate in checkpoint_candidates(
        str(raw),
        str(raw_run_dir) if raw_run_dir is not None else None,
        ckpt_dirs,
    ):
        if candidate.is_file():
            return candidate
    return None


def check_manifest(
    manifest_path: Path,
    ckpt_dirs: list[Path],
    margin_sec: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "manifest": str(manifest_path),
        "status": "unknown",
    }
    try:
        manifest = load_json(manifest_path)
    except Exception as exc:  # noqa: BLE001 - report and continue.
        result.update({"status": "bad_manifest", "error": str(exc)})
        return result

    checkpoint = resolve_checkpoint(manifest, ckpt_dirs)
    if checkpoint is None:
        result.update({
            "status": "missing_checkpoint",
            "checkpoint": str(raw_checkpoint_value(manifest)),
        })
        return result

    manifest_mtime = manifest_path.stat().st_mtime
    checkpoint_mtime = checkpoint.stat().st_mtime
    delta = manifest_mtime - checkpoint_mtime
    time_status = (
        "risky" if manifest_mtime + margin_sec < checkpoint_mtime else "ok"
    )
    completeness = result_completeness(manifest, manifest_path)
    status = (
        "incomplete_result"
        if completeness.get("complete") is False
        else time_status
    )
    result.update({
        "status": status,
        "checkpoint": str(checkpoint),
        "manifest_mtime": dt_from_mtime(manifest_path),
        "checkpoint_mtime": dt_from_mtime(checkpoint),
        "manifest_minus_checkpoint_sec": delta,
        "time_status": time_status,
        "result_completeness": completeness,
    })
    return result


def print_text(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        status = row["status"]
        if status == "ok":
            print(
                "OK "
                f"manifest={row['manifest']} "
                f"ckpt={row['checkpoint']} "
                f"delta_sec={row['manifest_minus_checkpoint_sec']:.3f}",
                flush=True,
            )
        elif status == "risky":
            print(
                "RISK "
                f"manifest={row['manifest']} "
                f"ckpt={row['checkpoint']} "
                f"manifest_time={row['manifest_mtime']} "
                f"ckpt_time={row['checkpoint_mtime']} "
                f"delta_sec={row['manifest_minus_checkpoint_sec']:.3f}",
                flush=True,
            )
        elif status == "incomplete_result":
            completeness = row.get("result_completeness", {})
            print(
                "INCOMPLETE "
                f"manifest={row['manifest']} "
                f"ckpt={row['checkpoint']} "
                f"time_status={row.get('time_status', '')} "
                f"reason={completeness.get('reason', '')} "
                f"rows={completeness.get('sample_rows', '')} "
                f"expected={completeness.get('expected_rows', '')}",
                flush=True,
            )
        else:
            print(
                f"{status.upper()} "
                f"manifest={row['manifest']} "
                f"checkpoint={row.get('checkpoint', '')} "
                f"error={row.get('error', '')}",
                flush=True,
            )


def main() -> int:
    args = parse_args()
    manifests = manifest_paths(args.result_dir)
    rows = [
        check_manifest(path, args.ckpt_dir, args.time_margin_sec)
        for path in manifests
    ]
    summary = {
        "total": len(rows),
        "ok": sum(row["status"] == "ok" for row in rows),
        "risky": sum(
            row["status"] == "risky"
            or row.get("time_status") == "risky"
            for row in rows
        ),
        "missing_checkpoint": sum(
            row["status"] == "missing_checkpoint" for row in rows
        ),
        "bad_manifest": sum(row["status"] == "bad_manifest" for row in rows),
        "incomplete_result": sum(
            row["status"] == "incomplete_result" for row in rows
        ),
    }
    if args.json:
        print(json.dumps({"summary": summary, "rows": rows}, indent=2))
    else:
        print_text(rows)
        print("summary=" + json.dumps(summary, sort_keys=True), flush=True)
    return (
        1
        if summary["total"] == 0
        or summary["risky"]
        or summary["missing_checkpoint"]
        or summary["bad_manifest"]
        or summary["incomplete_result"]
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
