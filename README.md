# PJ2-2026: CNN Training on CIFAR-10 & Batch Normalization Analysis

**Project 2 of "Neural Network and Deep Learning" — Fudan University**

**Author:** 潘艺赫 (Student ID: 23307110090)

---

## Overview

This repository contains all code, experiments, and the final report for Project 2. The project consists of two main tasks:

1. **Task 1 (60%):** Train CNN on CIFAR-10 with systematic ablation studies
   - Model variants: VGG-A (Base), +BN, +Dropout, +BN+Dropout
   - Ablation studies: activation functions (ReLU/LeakyReLU/GELU), loss functions (CE/LabelSmoothing), filter counts, optimizers (Adam/SGD)

2. **Task 2 (30%):** Analyze how Batch Normalization helps optimization
   - Loss landscape analysis across learning rates
   - Gradient predictiveness analysis
   - BN γ/β parameter distribution analysis
   - Feature map & t-SNE visualization

## Repository Structure

```
PJ2_2026/
├── report.tex              # LaTeX report source
├── report.pdf              # Compiled report
├── bib.bib                 # Bibliography
├── codes/
│   ├── VGG_BatchNorm/
│   │   ├── VGG_Loss_Landscape.py    # Main experiments (Task 1 & 2)
│   │   ├── extended_experiments.py   # Ablation studies & visualizations
│   │   ├── models/vgg.py            # VGG-A model variants
│   │   ├── data/loaders.py          # CIFAR-10 data pipeline
│   │   ├── utils/nn.py              # Weight initialization
│   │   └── data/                    # CIFAR-10 dataset (not tracked)
│   └── reports/
│       ├── figures/                 # All generated figures (7+ PNGs)
│       ├── models/                  # Trained model weights (.pth files)
│       └── summary.txt              # Experiment summary
```

## Setup & Usage

### Requirements

- Python 3.10+
- PyTorch 2.5+ with CUDA (or CPU)
- matplotlib, numpy, tqdm, scikit-learn

### Running Experiments

```bash
# Main experiments (VGG-A variants, loss landscape, gradients)
cd codes/VGG_BatchNorm
python VGG_Loss_Landscape.py

# Extended experiments (ablation studies, visualizations)
python extended_experiments.py
```

### Compiling the Report

```bash
# Requires XeLaTeX with fontspec and SimSun font
xelatex report.tex
bibtex report
xelatex report.tex
xelatex report.tex
```

## Key Results

| Model | Parameters | Best Val Acc |
|---|---|---|
| VGG-A (Base) | 9,750,922 | 74.29% |
| VGG-A + BN | 9,756,426 | **78.30%** |
| VGG-A + Dropout | 9,750,922 | 71.30% |
| VGG-A + BN + Dropout | 9,756,426 | 77.54% |

- BN improves accuracy by **+4.01%** with only **0.056%** parameter overhead
- BN smooths loss landscape (narrower loss variation across learning rates)
- BN reduces gradient norm CV from 0.82 → 0.51
- All BN γ parameters remain in healthy range, no dead channels

## Dataset

CIFAR-10: [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)

## References

- Santurkar et al., "How Does Batch Normalization Help Optimization?", NeurIPS 2018
- Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", 2014
- Krizhevsky & Hinton, "Learning Multiple Layers of Features from Tiny Images", 2009
