# Inference

This guide describes test-split inference with the released Retro and Ceder checkpoints, including the separate Retro Element remove-75 checkpoints.

## Released Checkpoints

From the repository root, set `DATA_DIR` to `resources/splits/<dataset>` and run the selected checkpoint:

```bash
DATA_DIR=resources/splits/retro bash launchers/infer_resource_checkpoint.sh retro element 7
```

Choose `element` for the paper's Element variant or `element_global` for Element + Global, and a seed from 7 through 11. The launcher loads the Stage-II checkpoint, model and schedule configs, and precursor-library files that match the selected dataset and variant.

The standard inference config uses 1,000 training diffusion steps, 100 reverse steps, 500 samples per target, and stores ranked results through Top-20. Repeated-sampling metrics use the article's drop-invalid policy: discard a draw if a non-empty precursor ID appears more than once, ignore empty padding, then rank the remaining sets by frequency with first occurrence breaking ties. New inference runs write `samples.jsonl` and aggregate `metrics.json` under `inference/<dataset>/<variant>/seed<seed>/`; the metrics file records this policy. Set `INFERENCE_ROOT` to change the output root, `BATCH_SIZE` or `NUM_WORKERS` to adjust loading, and `DEVICE` to select the inference device.

## Retro Element Remove-75

The remove-75 study has five Retro Element checkpoints stored under `resources/ckpts/remove75/retro/element/`. It evaluates the unchanged Retro test split with the full 798-precursor library, even though training excluded reactions containing the selected 75 precursor IDs. The model config and precursor-library files are shared with the main Retro Element release.

Set `DATA_DIR` to `resources/splits/retro`, which contains `retro_split.csv` and `retro_precursor_id.json`. The launcher selects the seed's checkpoint and uses the shared Retro Element model and inference resources:

```bash
DATA_DIR=resources/splits/retro bash launchers/infer_remove75_checkpoint.sh 7
```

Use seeds 7 through 11. The launcher uses 1,000 diffusion steps, 100 reverse steps, 500 samples per target, and stores ranked results through Top-20. Outputs are written under `inference/remove75/retro/element/seed<seed>/` by default; set `INFERENCE_ROOT` to change that location.

The released predictions are already packaged under `resources/predictions/remove75/retro/element/`. See the [resource inventory](../resources/README.md) for archive contents and the [training guide](training.md#retro-element-remove-75) for the holdout protocol.

The ZIP's per-seed `metrics.json` files contain the scores originally packaged; `drop_invalid_summary.json` contains the article-policy scores. To recalculate full-test metrics from an extracted seed's samples, run `python scripts/calc_metric.py --samples-path <seed-folder>/samples.jsonl --topk 20`.

The released archive contains full-test samples for all five seeds. Calculate metrics for the 176-row train-label-unseen subset and the 165-row explicit 75-ID holdout subset without rerunning inference:

```bash
python scripts/calc_remove75_subset_metrics.py
```

By default, the script reads the released prediction archive and split files, then writes `inference/remove75/retro/element/remove75_subset_metrics.json`. Pass `--predictions inference/remove75/retro/element` to recalculate from seed folders produced by the inference launcher. The two subsets are evaluated separately with drop-invalid scoring; all rows in each subset remain in its denominator. The output includes per-seed metrics and the five-seed mean and sample standard deviation.
