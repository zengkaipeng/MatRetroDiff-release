# MatRetroDiff

Official implementation of the **KDD 2027** paper **MatRetroDiff: Diffusion-Based Precursor Combination Prediction for Inorganic Materials Synthesis**.

Kaipeng Zeng, Shiyue Wang, Jing Gao, Wenpei Gao, Tong Zhu, and Junchi Yan

Given a target material's chemical formula, MatRetroDiff uses categorical diffusion to generate candidate sets of precursors for its synthesis.

## Environment Setup

Use a fresh environment with Python 3.10 or newer. The environment setup method is up to you.

**Install PyTorch before installing this package.** Select a PyTorch build that matches your CPU or CUDA setup from the [official installation selector](https://pytorch.org/get-started/locally/). The editable package install does not choose or install PyTorch.

Install the remaining runtime packages and the repository:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy tqdm
python -m pip install -e .
```

Check that PyTorch and the runtime packages import in the new environment:

```bash
python -c "import torch, numpy, pandas, scipy; print('torch', torch.__version__, 'CUDA available', torch.cuda.is_available())"
```

## Training

The Retro and Ceder benchmark split CSVs and precursor-ID maps are included under `resources/splits/`. The remove-75 filtered training split is under `resources/splits/remove75/retro/`.

The staged configs run Stage I with ordered set loss and slot positional encoding for 600 epochs, then Stage II with matched set loss and no slot positional encoding for 2,400 epochs. They use a 128-reaction training batch per GPU and a separate validation batch; the 48 GB reference values are 96 for Retro and 48 for Ceder. Run one dataset, model variant, and seed with the provided launcher:

```bash
DATA_DIR=resources/splits/retro NPROC_PER_NODE=4 bash launchers/train_two_stage.sh retro element 7
```

Choose `retro` or `ceder`, and pass `element` for the paper's Element variant or `element_global` for Element + Global; the latter's model config uses `condition_mode=mix`. Choose a seed. See the [training guide](docs/training.md) for run settings and the Retro Element remove-75 experiment.

## Inference

Use a released checkpoint to sample the test split. The launcher selects the checkpoint and matching inference resources by dataset, variant, and seed:

```bash
DATA_DIR=resources/splits/retro bash launchers/infer_resource_checkpoint.sh retro element 7
```

The standard inference configuration uses 500 samples per target and 100 reverse steps. Its launcher defaults to batch size 16 for Retro and 12 for Ceder; set `BATCH_SIZE` to override. Repeated-sampling metrics use the article's drop-invalid policy, which discards draws containing repeated non-empty precursor IDs. The [inference guide](docs/inference.md) also explains how to calculate the remove-75 subset metrics from the released predictions.

## Release Contents

The [resource inventory](resources/README.md) describes the packaged data, shared configs, checkpoints, prediction archives, and study resources.

The [case-study source table](docs/case_study_sources.md) lists the 20 target materials, reported precursor sets, and literature sources.

## License

The MatRetroDiff code is available under the [MIT License](LICENSE).
