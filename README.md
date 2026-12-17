# SpaTemporal

![image](https://github.com/JinyunNiu/SpaTemporal/blob/main/Overview.jpg)

## Overview

Biological development involves the emergence, expansion, and spatial reorganization of tissues and cell populations. Although spatiotemporal transcriptomics provides spatially resolved observations across developmental stages, inferring developmental trajectories from discrete tissue sections remains challenging due to pronounced morphological deformation and spatiotemporal heterogeneity. Here, we present SpaTemporal, a scalable deep learning framework for reconstructing developmental trajectories at the tissue and cell-type levels from spatiotemporal transcriptomics data. SpaTemporal constructs a three-dimensional spatiotemporal graph and combines masked self-supervised learning with cross-temporal triplet learning to generate temporally consistent latent representations. Based on these integrated representations and aligned spatial coordinates, SpaTemporal performs cross-temporal spatial matching to characterize spatial domain dynamics and reconstruct continuous developmental trajectories. Systematic benchmarking demonstrates that SpaTemporal outperforms competing methods in spatial domain identification and achieves anatomically coherent spatial alignment across diverse datasets. Applied to mouse embryogenesis, SpaTemporal efficiently integrates over 500,000 spots across eight stages, surpassing the scalability limits of existing tools to reveal the continuity and remodeling of major organs, while resolving fine-grained regional dynamics in the developing mouse brain. Analyses of the axolotl telencephalon and Alzheimer's disease mouse brains further uncover putative transitions from immature to mature neurons and candidate pathological domains enriched in complement genes. Together, SpaTemporal provides a versatile framework for investigating dynamic tissue organization and lineage relationships in complex biological systems.

## Datasets

All data used in this work are available at: https://zenodo.org/records/19591185.<br><br>
The mouse embryo and mouse brain datasets can be downloaded from here: [https://db.cngb.org/stomics/datasets/STDS0000058](https://db.cngb.org/stomics/datasets/STDS0000058).<br><br>
The American axolotl telencephalon dataset can be downloaded here: [https://db.cngb.org/stomics/datasets/STDS0000056/summary](https://db.cngb.org/stomics/datasets/STDS0000056/summary).<br><br>
The Alzheimer's disease mouse dataset can be downloaded here: https://singlecell.broadinstitute.org/single_cell/study/SCP1375/integrative-in-situ-mapping-of-single-cell-transcriptional-states-and-tissue-histopathology-in-an-alzheimer-disease-model#study-download.

## Repository Structure

```text
SpaTemporal/
├── alignment.py    # Spatial alignment
├── graph_3D.py     # Spatiotemporal graph construction
├── mnn.py          # Cross-time-point triplet construction
├── module.py       # Core network and masking-based data augmentation
├── process.py      # Data preprocessing
├── train.py        # Model training
└── utils.py        # Clustering and visualization
```

## Installation

For detailed instructions on environment setup, dependency installation, and SpaTemporal installation, please refer to the [Installation Guide](https://spatemporal-tutorials.readthedocs.io/en/latest/#installation).

All experiments were conducted using an NVIDIA GeForce RTX 4090 GPU.
  
## Running demos

These eight step-by-step tutorials demonstrate the complete SpaTemporal workflow, covering spatial alignment, spatiotemporal data integration, spatial domain identification, cross-stage correspondence, and developmental trajectory reconstruction and visualization.

Quick Start: https://spatemporal-tutorials.readthedocs.io/en/latest/

- Tutorial 1: Alignment of developmental mouse embryo data
- Tutorial 2: Alignment of developmental axolotl telencephalon data
- Tutorial 3: Alignment of mouse brain data across ages and Alzheimer’s disease conditions
- Tutorial 4: Integrating developmental mouse embryo data
- Tutorial 5: Integrating developmental mouse brain data
- Tutorial 6: Integrating developmental axolotl telencephalon data
- Tutorial 7: Integrating mouse brain data across ages and Alzheimer’s disease conditions
- Tutorial 8: Cross-stage correspondence and trajectory visualization of developmental mouse embryo data

## Benchmarking

To facilitate reproducibility, we provide the Jupyter notebooks and corresponding source code for all 12 competing methods evaluated in this study. These methods include GraphST, ICP, PASTE, PASTE2, SANTO, SEDR, SLAT, STAGATE, STAligner, STIFT, SpaBatch, and spCLUE.

All benchmarking notebooks and supporting code are available in the `Benchmarking/` directory. Each method is accompanied by a dedicated Jupyter notebook and a corresponding source code directory.

## Contact details
If you have any questions, please contact niujinyun@aliyun.com.



