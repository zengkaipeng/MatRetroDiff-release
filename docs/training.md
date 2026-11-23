# Training

This guide covers the shared two-stage configs for Retro and Ceder and the separate Retro Element remove-75 holdout experiment.

## Standard Two-Stage Training

Each benchmark's split CSV and precursor-ID map are packaged together:

```text
resources/splits/retro/
  retro_split.csv
  retro_precursor_id.json
resources/splits/ceder/
  ceder_split.csv
  ceder_precursor_id.json
```

Set `DATA_DIR` to `resources/splits/retro` or `resources/splits/ceder` when starting training.

Each `resources/configs/<dataset>/<variant>/` directory contains Stage-I and Stage-II model, schedule, EMA, and `training.json` configs shared across seeds. The training files hold shared run settings; launchers supply the data paths, seed, checkpoint, and output directory. The launcher runs both stages in sequence. Stage I trains with ordered set loss and slot positional encodings for 600 epochs; Stage II loads Stage I's selected checkpoint and trains with matched set loss and no slot positional encodings for 2,400 epochs. The stage behavior comes from the model configs and loss settings; there is no separate stage-selection flag.

From the repository root, run one dataset, variant, and seed from Linux or WSL with Bash:

```bash
DATA_DIR=resources/splits/retro NPROC_PER_NODE=4 bash launchers/train_two_stage.sh retro element 7
```

Use `retro` or `ceder`, `element` for the paper's Element variant or `element_global` for Element + Global, and a non-negative integer seed. The staged templates default to four distributed processes and 128 training reactions per process. Validation uses a separate `val_bs` because it samples repeated diffusion trajectories and needs a smaller batch. For the original repository's 48 GB reference profile, the staged configs use `val_bs=76` for Retro and `val_bs=36` for Ceder, per process/GPU. Override the validation batch for both stages with `VAL_BS`:

```bash
VAL_BS=24 DATA_DIR=resources/splits/retro bash launchers/train_two_stage.sh retro element 7
```

Lower it if validation runs out of memory; the training batch and optimizer settings remain unchanged.

Set `NPROC_PER_NODE` to change the number of processes and `CUDA_VISIBLE_DEVICES` to select visible GPUs. Set `OUTPUT_ROOT` to change the output location, `PYTHON_BIN` to select the Python executable, or `DRY_RUN=1` to print both resolved commands without starting training.

Runs are written under `runs/<dataset>/<variant>/seed<seed>/` by default. Stage outputs are named `stage_I_ordered_pe_e600` and `stage_II_matched_nope_e2400`; Stage II starts from the selected Stage-I `best_val_mrr.pt` checkpoint.

## Retro Element Remove-75

This is a Retro Element-only, five-seed controlled precursor holdout study. It uses the same 600-epoch ordered-PE Stage I and 2,400-epoch matched/no-PE Stage II schedule as the standard Element run.

The protocol removes every training reaction containing one of the 75 selected precursor IDs. The filtered split retains 22,866 of the original 24,034 training rows, while validation and test rows remain unchanged. Training uses the remaining 723 precursor IDs; inference and evaluation use the full 798-precursor library. The primary train-label-unseen subset has 176 test rows, and the explicit 75-ID holdout subset has 165 test rows.

The filtered split, filtered training ID map, and selection protocol are included in `resources/splits/remove75/retro/`. The experiment uses the shared Retro Element training settings and model configs under `resources/configs/retro/element/`, plus the full Retro precursor-ID map in `resources/splits/retro/`. Run one of the released study seeds with:

```bash
DATA_DIR=resources/splits/retro NPROC_PER_NODE=4 bash launchers/train_remove75.sh 7
```

Use seeds 7 through 11 to reproduce the released five-seed setting. Outputs are written under `runs/remove75/retro/element/seed<seed>/` by default.
