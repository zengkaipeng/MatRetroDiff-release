# Resource Inventory

This directory contains the staged configs, selected checkpoints, benchmark split data, prediction archives, and experiment metadata released with MatRetroDiff.

## Benchmark Split Data

`splits/retro/` contains `retro_split.csv` and `retro_precursor_id.json`; `splits/ceder/` contains `ceder_split.csv` and `ceder_precursor_id.json`. Each CSV includes training, validation, and test rows: Retro has 24,034 / 1,842 / 2,558 rows; Ceder has 44,736 / 2,254 / 2,934 rows. These files are the inputs expected by the active training and inference pipeline.

## Shared Configs

`configs/<dataset>/<variant>/` contains the Stage-I and Stage-II model, diffusion schedule, EMA, and training configs for Retro and Ceder. Each `training.json` contains settings shared across seeds; launchers provide the dataset, seed, checkpoint, and run paths. The `element` variant is the paper's Element model; `element_global` is Element + Global and uses `condition_mode=mix` in its model JSON.

`configs/<dataset>/<variant>/precursor_library/` contains the precursor table and inference sidecars required by the standard released checkpoints. `configs/inference_standard.json` sets the test split, 1,000 diffusion steps, 100 reverse steps, 500 samples per target, and Top-20 output.

## Selected Checkpoints

`ckpts/<dataset>/<variant>/seed<seed>/` contains one selected Stage-II `best_val_mrr.pt` checkpoint for each main-experiment dataset, variant, and seed 7 through 11. The release includes 20 main-experiment checkpoints in total.

## Full-Test Predictions

`predictions/full_test/retro/` and `predictions/full_test/ceder/` each contain one archive combining both variants and all five seeds. Each archive is split into parts smaller than 50,000,000 bytes.

Reassemble a split archive from its containing directory before extracting it:

```python
from pathlib import Path
from zipfile import ZipFile

parts = sorted(Path(".").glob("prediction.zip.[a-z]"))
archive = Path("prediction.zip")
archive.write_bytes(b"".join(part.read_bytes() for part in parts))
with ZipFile(archive) as zipped:
    zipped.extractall("unpacked")
```

## Twenty Literature Cases

`predictions/case_study_20/` contains the five-seed Element predictions with the base and ground-truth-extended precursor libraries, plus historical Mix reference results. The historical Mix results are provided for comparison and are not predictions from the released Element+Global seed checkpoints. The source materials, reported precursor sets, and literature DOIs are listed in the [case-study source table](../docs/case_study_sources.md).

## Retro Element Remove-75 Study

The remove-75 study is the Retro Element-only, five-seed controlled precursor holdout experiment. Its protocol removes every training reaction containing any of 75 selected precursor IDs, retaining 22,866 of 24,034 training rows; the validation and test splits remain unchanged. Training used 600 ordered-PE epochs followed by 2,400 matched/no-PE epochs, and evaluation uses the full 798-precursor library.

The primary train-label-unseen test subset contains 176 rows, while the explicit 75-ID holdout subset contains 165 rows. `splits/remove75/retro/` contains the filtered training CSV (`retro_split_zero_shot_remove75.csv`), filtered training precursor-ID map (`retro_precursor_id_zero_shot_remove75.json`), and `remove75_protocol.json`. Training validation uses the full Retro precursor-ID map at `splits/retro/retro_precursor_id.json`; test inference uses the full Retro split and precursor-ID map under `splits/retro/`. The five selected Stage-II checkpoints are under `ckpts/remove75/retro/element/seed<seed>/`; their model and inference resources are shared with the main Retro Element release under `configs/retro/element/`. `predictions/remove75/retro/element/` contains full-test samples for all five seeds, the article-policy `drop_invalid_summary.json`, and per-seed `metrics.json` files with the scores originally packaged. Use the summary or recalculate from the samples with the current drop-invalid code. Recalculate the two subset metrics with `python scripts/calc_remove75_subset_metrics.py`; see the [inference guide](../docs/inference.md#retro-element-remove-75) for details.
