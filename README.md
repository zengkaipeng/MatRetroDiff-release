# MatRetroDiff

MatRetroDiff is the official implementation of a diffusion model for predicting precursor sets for inorganic materials. This release provides the Element and Element + Global variants, staged training configurations, selected checkpoints, and prediction resources for the Retro and Ceder benchmarks.

## Model Names and Config Keywords

The paper names the two released variants by their conditioning inputs. Use the launcher and resource keyword shown here when selecting a staged configuration:

| Paper variant | Launcher and resource keyword | Model config `condition_mode` |
| --- | --- | --- |
| Element | `element` | `element` |
| Element + Global | `element_global` | `mix` |

For example, pass `element_global` to a launcher; the selected model JSON uses `condition_mode=mix` internally.

## Environment Setup

Use a fresh Python 3.10-or-newer environment. Conda and Docker are both suitable.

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

The staged configs run Stage I with ordered set loss and slot positional encoding for 600 epochs, then Stage II with matched set loss and no slot positional encoding for 2,400 epochs. Run one dataset, model variant, and seed with the provided launcher:

```bash
DATA_DIR=resources/splits/retro NPROC_PER_NODE=4 bash launchers/train_two_stage.sh retro element 7
```

Choose `retro` or `ceder`, `element` or `element_global` as described in [Model Names and Config Keywords](#model-names-and-config-keywords), and a seed. See the [training guide](docs/training.md) for run settings and the Retro Element remove-75 experiment.

## Inference

Use a released checkpoint to sample the test split. The launcher selects the checkpoint and matching inference resources by dataset, variant, and seed:

```bash
DATA_DIR=resources/splits/retro bash launchers/infer_resource_checkpoint.sh retro element 7
```

The standard inference configuration uses 500 samples per target and 100 reverse steps. See the [inference guide](docs/inference.md) for required data files, output paths, and the remove-75 checkpoints.

## Release Contents

The [resource inventory](resources/README.md) describes the packaged data, shared configs, checkpoints, prediction archives, and study resources.

The [case-study source table](docs/case_study_sources.md) lists the 20 target materials, reported precursor sets, and literature sources.
