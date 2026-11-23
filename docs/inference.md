# Inference

This guide describes test-split inference with the released Retro and Ceder checkpoints, including the separate Retro Element remove-75 checkpoints.

## Released Checkpoints

From the repository root, set `DATA_DIR` to `resources/splits/<dataset>` and run the selected checkpoint:

```bash
DATA_DIR=resources/splits/retro bash launchers/infer_resource_checkpoint.sh retro element 7
```

Choose `element` for the paper's Element variant or `element_global` for Element + Global, and a seed from 7 through 11. The launcher loads the Stage-II checkpoint, model and schedule configs, and precursor-library files that match the selected dataset and variant.

The standard inference config uses 1,000 training diffusion steps, 100 reverse steps, 500 samples per target, and stores ranked results through Top-20. For the original repository's 48 GB reference profile, the launcher defaults to batch size 15 for Retro and 7 for Ceder. These values scale the training validation batches of 76 and 36 from 100 to 500 samples per target; they are starting points, not GPU-memory requirements. Set `BATCH_SIZE` to override the default or reduce it if inference runs out of memory. For example, run Retro inference with batch size 8 using:

```bash
BATCH_SIZE=8 DATA_DIR=resources/splits/retro bash launchers/infer_resource_checkpoint.sh retro element 7
```

Repeated-sampling metrics use the article's drop-invalid policy: discard a draw if a non-empty precursor ID appears more than once, ignore empty padding, then rank the remaining sets by frequency with first occurrence breaking ties. New inference runs write `samples.jsonl` and aggregate `metrics.json` under `inference/<dataset>/<variant>/seed<seed>/`; the metrics file records this policy. Set `INFERENCE_ROOT` to change the output root, `NUM_WORKERS` to adjust loading, and `DEVICE` to select the inference device.

## Retro Element Remove-75

The remove-75 study has five Retro Element checkpoints stored under `resources/ckpts/remove75/retro/element/`. It evaluates the unchanged Retro test split with the full 798-precursor library, even though training excluded reactions containing the selected 75 precursor IDs. The model config and precursor-library files are shared with the main Retro Element release.

Set `DATA_DIR` to `resources/splits/retro`, which contains `retro_split.csv` and `retro_precursor_id.json`. The launcher selects the seed's checkpoint and uses the shared Retro Element model and inference resources:

```bash
DATA_DIR=resources/splits/retro bash launchers/infer_remove75_checkpoint.sh 7
```

Use seeds 7 through 11. The launcher uses 1,000 diffusion steps, 100 reverse steps, 500 samples per target, and stores ranked results through Top-20. It defaults to batch size 15, matching the 48 GB Retro reference profile; set `BATCH_SIZE` to override it. Outputs are written under `inference/remove75/retro/element/seed<seed>/` by default; set `INFERENCE_ROOT` to change that location.

The released predictions are already packaged under `resources/predictions/remove75/retro/element/`. See the [resource inventory](../resources/README.md) for archive contents and the [training guide](training.md#retro-element-remove-75) for the holdout protocol.

The ZIP's per-seed `metrics.json` files contain the scores originally packaged; `drop_invalid_summary.json` contains the article-policy scores. To recalculate full-test metrics from an extracted seed's samples, run `python scripts/calc_metric.py --samples-path <seed-folder>/samples.jsonl --topk 20`.

The released archive contains full-test samples for all five seeds. The reusable `calc_holdout_subset_metrics.py` script accepts a holdout-ID JSON, the test and retained-training CSVs, and prediction results. It calculates both the subset with at least one precursor absent from retained training labels and the subset involving a listed holdout precursor. For the packaged remove-75 study, run:

```bash
python scripts/calc_holdout_subset_metrics.py \
  --holdout-ids-json resources/splits/remove75/retro/remove75_protocol.json \
  --holdout-ids-key remove75.held_out_ids \
  --test-csv resources/splits/retro/retro_split.csv \
  --train-csv resources/splits/remove75/retro/retro_split_zero_shot_remove75.csv \
  --results resources/predictions/remove75/retro/element/prediction.zip \
  --output inference/remove75/retro/element/remove75_subset_metrics.json
```

Use the same options with your own holdout-ID JSON, test CSV, retained-training CSV, and result archive or directory to evaluate another holdout experiment. A JSON list can be supplied directly; for a nested object, use `--holdout-ids-key` with its dot-separated key path. The script accepts a ZIP containing one `samples.jsonl` per run, a directory containing run folders, or a single `samples.jsonl` file. Its CSV options also allow alternate split, target, precursor-ID, and row-index column names. By default, row indices are the rows' positions in the full CSV, matching the inference records; if you use a filtered CSV with a separate source-index column, pass that column with `--row-index-column`. Both subsets use drop-invalid scoring, and every selected row stays in its denominator. The output contains per-run scores and the mean and sample standard deviation; an empty subset is reported with null metric values.
