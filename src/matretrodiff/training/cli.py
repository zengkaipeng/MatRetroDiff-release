from __future__ import annotations

import argparse
from pathlib import Path


def build_usd3_arg_parser(
    description: str = "Train USD3* set diffusion.",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help=(
            "Directory used for dataset-prefix lookup. With --dataset, the "
            "script reads {dataset}_split.csv and "
            "{dataset}_precursor_id.json from this directory. Ignored when "
            "explicit split/ID paths are passed."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=["retro", "ceder"],
        default=None,
        help=(
            "Optional benchmark prefix. It is only needed when data-dir "
            "contains multiple benchmark file pairs and explicit paths are "
            "not passed."
        ),
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help=(
            "Explicit split CSV path. Pass this with --precursor-id-json to "
            "use the shared retro/ceder loader without a dataset prefix."
        ),
    )
    parser.add_argument(
        "--precursor-id-json",
        type=Path,
        default=None,
        help=(
            "Explicit precursor ID JSON path. If it has no empty precursor, "
            "model index 0 is prepended as empty. If it already has one, "
            "that empty entry is remapped to model index 0."
        ),
    )
    parser.add_argument(
        "--val-precursor-id-json",
        type=Path,
        default=None,
        help=(
            "Optional precursor ID JSON used for validation. Defaults to "
            "--precursor-id-json."
        ),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="JSON model architecture config produced under configs/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Root directory for run logs. Artifacts are saved under "
            "output-dir/log-name when --log-name is passed, otherwise under "
            "output-dir/<time.time()>."
        ),
    )
    parser.add_argument(
        "--log-name",
        default=None,
        help=(
            "Optional run directory name under --output-dir. Omit it to use "
            "a timestamp from time.time()."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of reactions per optimizer step.",
    )
    parser.add_argument(
        "--val-bs",
        type=int,
        default=-1,
        help=(
            "Validation DataLoader batch size. Use <=0 to match "
            "--batch-size."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of full passes over the selected training split.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--lrgamma",
        type=float,
        default=1.0,
        help=(
            "Per-epoch ExponentialLR gamma. The default 1.0 keeps the "
            "learning rate unchanged."
        ),
    )
    parser.add_argument(
        "--lr-decay-start",
        type=int,
        default=0,
        help=(
            "Last epoch before exponential LR decay starts. Zero preserves "
            "the historical behavior of starting decay after warmup."
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=4,
        help=(
            "Number of initial epochs using per-batch linear LR warmup from "
            "5 percent of the current LR to the current LR. The per-epoch "
            "ExponentialLR starts after these warmup epochs. Use 0 to "
            "disable warmup."
        ),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-5,
        help="AdamW weight decay.",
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
        default=8,
        help=(
            "Fixed generated set size. Missing labels are filled with the "
            "valid empty precursor class at index 0."
        ),
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=1000,
        help=(
            "Number of discrete diffusion timesteps. Use 0 for "
            "continuous-time USD3 diffusion."
        ),
    )
    parser.add_argument(
        "--num-backward-steps",
        type=int,
        default=-1,
        help=(
            "Reverse sampling steps for validation sampling. Use -1 to "
            "match --num-steps in discrete mode. Required as a positive "
            "integer when --num-steps=0."
        ),
    )
    parser.add_argument(
        "--schedule-config",
        type=Path,
        default=None,
        help=(
            "Required JSON for all diffusion schedule parameters. Use "
            "configs/diffusion/cosine_default.json to reproduce the current "
            "default cosine schedule."
        ),
    )
    parser.add_argument(
        "--coeff-ce",
        type=float,
        default=1.0,
        help="Weight for matched cross-entropy loss. USD3* uses 1.0.",
    )
    parser.add_argument(
        "--coeff-vlb",
        type=float,
        default=1.0,
        help="Weight for matched VLB loss. USD3* uses 1.0.",
    )
    parser.add_argument(
        "--set-loss-mode",
        choices=["matched", "ordered"],
        default="matched",
        help=(
            "Set-loss target alignment. matched uses Hungarian matching; "
            "ordered sorts non-empty precursor IDs ascending and appends "
            "empty precursor slots using the batch empty index."
        ),
    )
    parser.add_argument(
        "--exact-vlb",
        action="store_true",
        help="Use exact KL VLB instead of USD3* simplified L2 VLB.",
    )
    parser.add_argument(
        "--simplified-max-val",
        type=float,
        default=1.0,
        help="Clip value for the USD3* simplified VLB phi factor.",
    )
    parser.add_argument(
        "--marginal-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON mapping precursor formula to noising probability. "
            "Missing means uniform over all classes, including empty."
        ),
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=0.0,
        help=(
            "Clip global gradient norm after backward. Use 0 to disable; "
            "the USD3 paper used 1.0 in its experiments."
        ),
    )
    parser.add_argument(
        "--ema-config",
        type=Path,
        default=None,
        help=(
            "Optional EMA JSON config. Omit it to train without EMA. The "
            "provided configs/ema/cosine_gamma_0.999_20k.json enables cosine "
            "EMA with decay/max gamma 0.999 over 20000 optimizer steps."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional checkpoint path. By default this must be a lightweight "
            "model-weight checkpoint and only model weights are loaded. With "
            "--resume-all, this must be a full last.pt-style training "
            "checkpoint or a run directory containing last.pt."
        ),
    )
    parser.add_argument(
        "--allow-nonstrict-load",
        dest="allow_nonstrict_load",
        action="store_true",
        help=(
            "Load model weights with strict=False. This is useful only for "
            "intentional architecture-compatible checkpoint migrations, such "
            "as dropping unused whole-mode CA/SA norm modules."
        ),
    )
    parser.add_argument(
        "--resume-all",
        action="store_true",
        help=(
            "Resume the full training experiment from --checkpoint, "
            "including training args, optimizer, LR scheduler, warmup, "
            "and EMA state."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for Python and torch.",
    )
    parser.add_argument(
        "--save-start",
        type=int,
        default=0,
        help=(
            "First epoch eligible for periodic checkpoint saves. Only used "
            "when --save-every is positive."
        ),
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help=(
            "Save epoch_NNNN.pt every N eligible epochs. Use 0 to disable "
            "periodic checkpoints; last.pt is still updated every epoch."
        ),
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=5,
        help=(
            "Run one-sample validation and compute approximate Combo@1 "
            "every N epochs. Use 0 to disable validation sampling."
        ),
    )
    parser.add_argument(
        "--eval-sample-time",
        type=int,
        default=1,
        help=(
            "Validation sample count per target. Use 1 for current top-1 "
            "evaluation. Values from 2 to 49 are resolved to 1 because "
            "top-k and MRR need at least 50 repeated samples."
        ),
    )
    parser.add_argument(
        "--scilence",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device string. Omit to prefer cuda when available.",
    )
    return parser
