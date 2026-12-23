<div align="center">

# Federated VAE-BGM

**Collaborative synthetic data generation**

[![Paper](https://img.shields.io/badge/Paper-2025-24476e)](https://doi.org/10.3390/bdcc9020018) [![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="docs/overview.svg" alt="Federated VAE-BGM: conceptual workflow of the published method" width="100%">

[Paper](https://doi.org/10.3390/bdcc9020018) - [Getting started](#getting-started) - [Data and reproducibility](#data-and-reproducibility) - [Citation](#citation)

</div>

## Overview

A simulation framework comparing isolated training, FedAvg and Synthetic Data Sharing (SDS) with VAE-BGM in data-scarce, heterogeneous settings. The study assesses similarity using Jensen–Shannon divergence and predictive utility using classification accuracy.

### What's included

- Scripts for federated VAE-BGM experiments under different data distributions.
- Prepared datasets, saved trained models and updated results as described in the original repository.
- Comparative results for isolated training, FedAvg and synthetic sharing.

## Getting started

The maintained environment was tested on Linux with **Python 3.12** and **PyTorch 2.16.0 (CPU)**. The originally documented Python version was 3.8; see [security and historical reproducibility notes](SECURITY.md) before attempting to reproduce earlier experiments.

```bash
git clone https://github.com/Patricia-A-Apellaniz/fed_vae.git
cd fed_vae
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt -c constraints-audit.txt
source .venv/bin/activate
```

Install [uv](https://docs.astral.sh/uv/) first. The pinned dependencies and constraints describe the independently tested Linux CPU environment; GPU execution and full experiments have not been retested.

## Running the experiments

Edit the experimental parameters in [`main.py`](main.py) (node sizes, IID/non-IID setting, rounds, seeds and training flag). Run from the repository root:

```bash
python main.py
```

Saved model results are under `results/`. Review the `train` setting before rerunning training.

## Data and reproducibility

The article uses Diabetes_H and Heart datasets, derived from BRFSS survey data. The [Diabetes Health Indicators source](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and the Heart source are identified in Section 3.1 of the paper. Consult the paper and `data_utils.py` for data partitioning.

- Cite the original data providers as well as the publication. Public availability is not a blanket right to redistribute data or pretrained artifacts.
- Dataset-specific licenses, consent conditions and access restrictions remain applicable. The repository software license does not override them.
- Keep experiment configurations, random seeds, package versions and the Git commit used for a run (e.g. `git rev-parse HEAD`). Save the installed environment with `python -m pip freeze` after confirming the scripts work.
- No paper-specific Git tag or archival software DOI has been established by this documentation update; cite the publication DOI and record the precise Git commit used. Existing saved models and results are provided where available. Treat regeneration and comparison against the published results as separate verification steps.

Base model: [VAE-BGM](https://github.com/Patricia-A-Apellaniz/vae-bgm_data_generator). The experiments assess empirical properties; synthetic data sharing is not a formal differential privacy guarantee.

## Citation

Patricia A. Apellániz, Juan Parras, Santiago Zazo (2025). *Improving Synthetic Data Generation Through Federated Learning in Scarce and Heterogeneous Data Scenarios.* Big Data and Cognitive Computing, 9(2), 18. [DOI: 10.3390/bdcc9020018](https://doi.org/10.3390/bdcc9020018).

```bibtex
@article{apellaniz2025fedvae,
  title = {Improving Synthetic Data Generation Through Federated Learning in Scarce and Heterogeneous Data Scenarios},
  author = {Apellániz, Patricia A. and Parras, Juan and Zazo, Santiago},
  journal = {Big Data and Cognitive Computing},
  year = {2025},
  volume = {9},
  number = {2},
  pages = {18},
  doi = {10.3390/bdcc9020018}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

## License

The original software is distributed under the [MIT License](LICENSE). Third-party code, datasets and model artifacts remain subject to their own terms; see the data and reproducibility section.

## Contact

Patricia A. Apellániz - [Research website](https://patricia-a-apellaniz.github.io/) - [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)


## Technical checks

On 23 December 2026 a clean, independent Python 3.12 CPU environment passed the dependency consistency check and the repository's synthetic smoke test (VAE loss/backpropagation, restricted checkpoint round-trip, synthetic IID partition). Run:

```bash
.venv/bin/python scripts/smoke_test.py
```

These checks exercise generated fixtures, not the paper's datasets, and do not certify reproduction of the published results. See [SECURITY.md](SECURITY.md) for the dependency scan, known limitations and historical environment reference.
