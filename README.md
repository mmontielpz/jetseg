# JetSeg

**Efficient Real-Time Semantic Segmentation Model for Low-Power GPU-Embedded Systems**

[![arXiv](https://img.shields.io/badge/arXiv-2305.11419-b31b1b.svg)](https://arxiv.org/abs/2305.11419)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-blue.svg)](LICENSE)

[Miguel Lopez-Montiel](https://github.com/mmontielpz), Daniel Alejandro Lopez, Oscar Montiel

[Paper](https://arxiv.org/abs/2305.11419) · [PDF](https://arxiv.org/pdf/2305.11419) · [DOI](https://doi.org/10.48550/arXiv.2305.11419)

## Overview

JetSeg is a PyTorch research implementation of an efficient semantic segmentation architecture designed for resource-constrained GPU platforms. It investigates the trade-offs between segmentation accuracy, computational complexity, memory consumption, and inference speed.

## Architecture

| Component | Role |
| --- | --- |
| JetNet | Lightweight encoder designed for embedded GPU execution |
| JetBlock | Efficient feature extraction block |
| JetConv | Combines asymmetric, conventional and depthwise-dilated convolutions |
| RegSeg | Adapted decoder for semantic segmentation |
| JetLoss | Combines precision, recall and IoU-based loss terms |

The model implementation is available in [modules/model.py](modules/model.py), with encoder and decoder implementations in [modules/encoder.py](modules/encoder.py) and [modules/decoder.py](modules/decoder.py).

## Research results

The [2023 preprint](https://arxiv.org/abs/2305.11419) reports up to 2× inference speed relative to selected comparison models on NVIDIA Titan RTX and Jetson Xavier under the paper's experimental conditions. Consult the paper for the exact comparisons, configurations and accuracy–efficiency trade-offs.

These are historical reported results, not newly reproduced measurements.

## Getting started

This repository preserves the original research implementation. The historical Conda environment is provided in [config/nips23.yml](config/nips23.yml) and includes Python 3.8.16, PyTorch 2.0.0 and torchvision 0.15.1. The scripts use CUDA.

```bash
git clone https://github.com/mmontielpz/jetseg.git
cd jetseg
conda env create -f config/nips23.yml
conda activate nips2023
```

The environment export contains Linux-specific package pins and an original machine-specific prefix. Review or remove that prefix if necessary. Embedded ARM64 systems may require platform-specific PyTorch packages. Installation has not been revalidated against current dependencies.

### Dataset

The implemented dataset loader supports CamVid. Prepare the dataset separately in the following structure:

```text
data/camvid/
  class_dict.csv
  train/
  train_labels/
  val/
  val_labels/
  test/
  test_labels/
```

The loader expects corresponding masks with an `_L` suffix before the file extension. See [modules/dataset.py](modules/dataset.py) and [modules/mltools.py](modules/mltools.py). Cityscapes is a placeholder in the current loader.

### Training and evaluation

Run scripts from the `py/` directory because the original path helpers resolve data and output paths relative to the working directory's parent.

```bash
mkdir -p train results
cd py
python train.py --dataset_name camvid --jsc 0 --jsm 3 --num_epochs 25 --batch_size 4
python test.py --help
python eval.py --dataset_name camvid --jsc 0 --jsm 3
```

Evaluation requires a matching trained checkpoint. Use trusted checkpoints only. These commands reflect the source interface; they have not been executed as part of this documentation update.

### Performance profiling

From the same `py/` directory:

```bash
python perf.py --jsc 0 --jsm 3 --platform_name xavier --img_size 512 256
```

The profiler records inference latency, FPS, computational operations, parameter counts and memory-related metrics. The platform name is a reporting label; set it to the hardware actually used. This script constructs a model without loading a trained checkpoint and is not an accuracy evaluation.

## Repository structure

| Path | Contents |
| --- | --- |
| [config/](config/) | Architecture configuration and historical environment |
| [modules/](modules/) | Model, data loading, losses, metrics and profiling |
| [py/](py/) | Training, testing, evaluation and performance scripts |
| [nb/](nb/) | Research notebooks |
| [sh/](sh/) | Original experiment orchestration scripts |

## Reproducibility status

- Original source code and environment specification are available.
- Dataset files and pretrained checkpoints are not included in the inspected repository tree.
- Modern dependency compatibility and end-to-end reproduction remain unverified.
- For comparisons, record the commit, hardware, software versions, input dimensions and benchmark settings.

## Citation

If you use JetSeg in your research, please cite:

```bibtex
@article{lopezmontiel2023jetseg,
  title={JetSeg: Efficient Real-Time Semantic Segmentation Model for Low-Power GPU-Embedded Systems},
  author={Lopez-Montiel, Miguel and Lopez, Daniel Alejandro and Montiel, Oscar},
  journal={arXiv preprint arXiv:2305.11419},
  year={2023},
  doi={10.48550/arXiv.2305.11419}
}
```

## License

This work is licensed under the [Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). See [LICENSE](LICENSE).
