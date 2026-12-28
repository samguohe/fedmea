<div align="center">

# FedMEA: A Multi-Expert Adaptive Framework for Test-Time Personalization in Federated Learning

[![Paper](https://img.shields.io/badge/Paper-ScienceDirect-blue.svg)](https://www.sciencedirect.com/science/article/abs/pii/S0306457326003602)
[![Journal](https://img.shields.io/badge/Journal-Information%20Processing%20%26%20Management-007398.svg)](https://www.sciencedirect.com/science/article/abs/pii/S0306457326003602)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.ipm.2026.104969-brightgreen.svg)](https://doi.org/10.1016/j.ipm.2026.104969)
[![Framework](https://img.shields.io/badge/Built%20on-FedML-orange.svg)](https://github.com/FedML-AI/FedML)
[![License](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE)

**Sanchuan Guo**<sup>1</sup>, **Zongyi Chen**<sup>2</sup>, **Chaozhuo Li**<sup>1,\*</sup>, **Yichi Zhang**<sup>1</sup>, **Xi Zhang**<sup>1</sup>

<sup>1</sup> School of Cyberspace Security, Beijing University of Posts and Telecommunications, Beijing, China<br>
<sup>2</sup> National Institute for Data Science in Health and Medicine, Xiamen University, Xiamen, China<br>
<sup>\*</sup> Corresponding author: `lichaozhuo@bupt.edu.cn`

[Overview](#overview) •
[Methodology](#methodology) •
[Main Results](#main-results) •
[Repository Structure](#repository-structure) •
[Installation](#installation) •
[Quick Start](#quick-start) •
[Citation](#citation)

</div>

---

## Overview

This is the official repository for the paper [**"A multi-expert adaptive framework for test-time personalization in federated learning"**](https://www.sciencedirect.com/science/article/abs/pii/S0306457326003602), published in *Information Processing & Management* (Vol. 63, 2026, Article 104969).

Client data heterogeneity (non-IID distributions) in Federated Learning (FL) severely limits the generalization ability of a single global model across diverse and shifting test distributions, while conventional Personalized Federated Learning (PFL) methods often degrade under out-of-distribution (OOD) label shifts.

**FedMEA** (**M**ulti-**E**xpert Federated **A**daptive Learning) resolves this trade-off by decoupling training and inference into two stages:
1. **Expert Model Extraction (Training Phase):** Decouples client models and clusters clients using only their classification-layer parameters via **Mean-Shift** (without requiring a pre-set cluster count $K$ or sharing gradients/raw data), followed by intra-cluster aggregation to distill a library of $M$ specialized federated expert models.
2. **Self-Supervised Multi-Expert Adaptation (Test-Time Adaptation Phase):** Dynamically learns lightweight ensemble weights $\mathbf{a} \in \mathbb{R}^M$ over frozen expert models by maximizing prediction stability across SimCLR-style augmented views of unlabeled test samples—requiring **no ground-truth labels**, **no prior knowledge of test distributions**, and **no backpropagation through deep backbones**.

### Key Highlights
- **No Pre-set Cluster Number ($K$) & Gradient-Free Clustering:** Automatically discovers latent client distributions in Round 1 using decoupled classification-layer parameters.
- **Label-Free & Data-Efficient TTA:** Adapts to unseen test label shifts using unlabeled test samples (as little as **10%** of the test set achieves strong adaptation performance).
- **Episodic, Lightweight Overhead:** Expert backbones remain frozen during TTA; gradients are computed only for the $M$-dimensional ensemble weight vector $\mathbf{a}$.
- **Strong Generalization & Scalability:** Improves average global accuracy by **+26.3%** over FedAvg and **+26.5%** over FedProx across four benchmarks, and scales effectively to deeper architectures such as **ResNet-18**.

<div align="center">
  <img src="assets/motivation.png" alt="Motivation of FedMEA" width="75%">
  <br>
  <em>Fig. 1. Top: Existing FL methods struggle with diverse test distributions using a single global model. Bottom: FedMEA distills multiple expert models and dynamically adapts their ensemble weights at test time.</em>
</div>

---

## Methodology

<div align="center">
  <img src="assets/overview.png" alt="Overview of the FedMEA Framework" width="95%">
  <br>
  <em>Fig. 2. Overview of the FedMEA framework: (a) Client-side local training; (b) Server-side decoupled classification-layer clustering for expert model extraction and self-supervised test-time adaptation.</em>
</div>

FedMEA operates across three decoupled lifecycle phases:

1. **Federated Training (Expert Extraction):**
   - Clients perform local training on private data and upload model parameters $\{\theta_k\}_{k=1}^K$ to the server.
   - In the first round, the server decouples each client model $\theta_k = \{\theta_k^r, \theta_k^c\}$ and clusters clients based solely on the classification layer parameters $\{\theta_k^c\}_{k=1}^K$ using Mean-Shift to form $M$ clusters $\{\mathcal{S}_m\}_{m=1}^M$.
   - The server performs intra-cluster aggregation $\hat{\theta}_m = \frac{1}{|\mathcal{S}_m|} \sum_{k \in \mathcal{S}_m} \theta_k$ and synchronizes each expert model $\hat{\theta}_m$ with clients in cluster $\mathcal{S}_m$ over subsequent rounds.
2. **Local Test-Time Adaptation (TTA):**
   - For unlabeled test samples $\mathbf{x}_i \in D^{\text{test}}$, two stochastic augmented views $\mathbf{x}_i^{(1)}, \mathbf{x}_i^{(2)}$ (random resized crop, horizontal flip, color jitter, Gaussian blur) are passed through the $M$ frozen expert models.
   - A normalized learnable weight vector $\mathbf{a} = [a_1, \dots, a_M]$ combines the expert logits, and $\mathbf{a}$ is optimized to maximize prediction consistency between the two views:
     $$\mathcal{J}_i = \mathbf{y}_i^{(1)} \cdot \mathbf{y}_i^{(2)}, \quad \mathbf{y}_i^{(v)} = \sigma\left(\sum_{m=1}^{M} a_m f(\hat{\theta}_m, \mathbf{x}_i^{(v)})\right)$$
3. **Standard Inference:**
   - Once $\mathbf{a}$ is calibrated, inference on incoming test samples requires only a single forward pass per expert with no further adaptation overhead.

---

## Main Results

### 1. Personalized (Local) and Generalization (All) Accuracy (%)
Comparison of Top-1 test accuracy (mean $\pm$ std over 5 independent runs) on four benchmarks under non-IID partitions (10 clients, 2 classes per client):

| Method | FMNIST (Local) | FMNIST (All) | SVHN (Local) | SVHN (All) | CIFAR-10 (Local) | CIFAR-10 (All) | CINIC-10 (Local) | CINIC-10 (All) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FedAvg | 99.41 ± 0.72 | 86.91 ± 11.66 | 97.87 ± 1.24 | 79.53 ± 5.59 | 90.56 ± 5.58 | 61.82 ± 11.37 | 86.50 ± 7.18 | 49.75 ± 12.27 |
| FedProx | 99.43 ± 0.81 | 87.08 ± 11.97 | 97.83 ± 1.43 | 79.93 ± 6.03 | 90.19 ± 5.73 | 60.76 ± 11.50 | 86.22 ± 8.05 | 49.30 ± 12.68 |
| CFL | 99.41 ± 0.73 | 32.54 ± 9.61 | 97.93 ± 1.23 | 21.70 ± 1.15 | 90.52 ± 5.33 | 19.47 ± 1.96 | 86.58 ± 7.98 | 17.63 ± 1.81 |
| FedPer | 98.02 ± 1.00 | 19.90 ± 0.17 | 99.47 ± 0.73 | 19.62 ± 0.15 | 91.02 ± 5.00 | 26.34 ± 15.92 | 86.78 ± 7.70 | 17.28 ± 1.52 |
| FedRep | 99.36 ± 0.75 | 30.02 ± 7.60 | 96.27 ± 1.74 | 19.30 ± 0.28 | 91.24 ± 5.22 | 19.29 ± 1.54 | 86.68 ± 7.53 | 17.47 ± 1.63 |
| KNN-Per | 99.40 ± 0.75 | 31.71 ± 8.60 | 97.90 ± 1.24 | 21.62 ± 1.10 | 90.10 ± 4.41 | 19.02 ± 1.86 | 86.35 ± 7.64 | 17.70 ± 1.81 |
| FedRoD-PM | **99.61 ± 0.65** | 19.92 ± 0.13 | 94.22 ± 2.27 | 18.86 ± 0.40 | 90.08 ± 5.17 | 18.03 ± 1.03 | 84.33 ± 8.04 | 16.85 ± 1.69 |
| FedRoD-GM | 58.60 ± 7.85 | 71.79 ± 11.69 | 55.05 ± 11.08 | 56.51 ± 11.52 | 45.09 ± 15.69 | 47.71 ± 17.06 | 38.75 ± 16.69 | 40.73 ± 18.88 |
| FedTHE | 99.05 ± 1.34 | 50.61 ± 10.40 | 96.90 ± 2.02 | 47.51 ± 6.85 | 92.21 ± 4.53 | 28.92 ± 6.04 | 87.08 ± 6.83 | 20.71 ± 4.15 |
| **FedMEA (Ours)** | 98.01 ± 1.17 | **99.38 ± 0.89** | **99.62 ± 0.60** | **98.19 ± 1.10** | **95.15 ± 3.07** | **95.57 ± 3.34** | **89.98 ± 5.67** | **90.08 ± 6.21** |

<div align="center">
  <img src="assets/results_comparison.png" alt="Generalization Test Accuracy Comparison" width="75%">
  <br>
  <em>Fig. 3. Generalization test accuracy (%) comparison of FedMEA against FedAvg and FedProx across FMNIST, SVHN, CIFAR-10, and CINIC-10.</em>
</div>

### 2. Robustness under Dirichlet Non-IID ($\alpha = 0.1$)

| Method | FMNIST | SVHN | CIFAR-10 | CINIC-10 |
| :--- | :---: | :---: | :---: | :---: |
| FedAvg | 95.35 ± 2.79 | 75.19 ± 4.62 | 57.89 ± 7.01 | 56.93 ± 6.83 |
| FedPer | 40.40 ± 8.19 | 23.28 ± 5.91 | 18.46 ± 6.71 | 29.26 ± 7.33 |
| FedProx | 95.87 ± 2.53 | 76.35 ± 4.10 | 57.89 ± 6.86 | 55.52 ± 7.02 |
| FedRoD | 50.12 ± 9.65 | 24.39 ± 6.79 | 19.71 ± 7.43 | 28.35 ± 8.11 |
| **FedMEA (Ours)** | **99.15 ± 0.92** | **92.98 ± 1.77** | **88.67 ± 2.63** | **75.06 ± 3.41** |

### 3. Scalability to Deeper Architectures (ResNet-18, 50 Rounds)

| Method | FMNIST | SVHN | CIFAR-10 | CINIC-10 |
| :--- | :---: | :---: | :---: | :---: |
| FedAvg | 21.27 ± 1.12 | 18.81 ± 1.27 | 17.26 ± 2.17 | 17.33 ± 0.32 |
| FedProx | 19.99 ± 0.72 | 18.02 ± 1.19 | 17.31 ± 1.23 | 18.24 ± 1.21 |
| FedPer | 19.97 ± 0.51 | 17.83 ± 0.87 | 17.96 ± 1.35 | 16.55 ± 1.01 |
| FedRep | 19.96 ± 0.59 | 18.77 ± 1.12 | 18.15 ± 0.34 | 15.77 ± 0.92 |
| FedRoD-GM | 19.98 ± 1.53 | 18.73 ± 3.71 | 18.31 ± 2.12 | 17.06 ± 1.64 |
| **FedMEA (Ours)** | **99.85 ± 0.05** | **97.51 ± 0.54** | **94.00 ± 1.62** | **80.76 ± 3.23** |

---

## Repository Structure

This codebase is built upon the [FedML](https://github.com/FedML-AI/FedML) distributed federated learning framework. The core FedMEA modules are organized as follows:

```text
fedmea/
├── assets/                                  # Paper figures for README presentation
├── docs/                                    # Legacy FedML reference documentation
├── fedml_api/
│   ├── distributed/
│   │   ├── fedmea/                          # Core FedMEA implementation
│   │   │   ├── FedAVGAggregator.py          # Client clustering, intra-cluster aggregation & TTA
│   │   │   ├── FedAvgServerManager.py       # Server-side coordination & expert dispatch
│   │   │   ├── FedAvgClientManager.py       # Client-side communication handler
│   │   │   ├── FedAVGTrainer.py             # Local client training loop
│   │   │   ├── MyModelTrainer.py            # Model training & TTA validation routines
│   │   │   ├── FedAvgAPI.py                 # Distributed FedMEA entry API
│   │   │   └── message_define.py            # Server-client message definitions
│   │   ├── fedavg/                          # Baseline FedAvg implementation
│   │   └── utils/                           # GPU mapping & IP configuration utilities
│   └── utils/                               # Logging & context utilities
├── fedml_core/                              # FedML core distributed & non-IID partitioning modules
├── fedml_experiments/
│   └── distributed/
│       └── fedmea/                          # FedMEA experiment entry points & configs
│           ├── main_fedavg.py               # Main distributed training & TTA script
│           ├── run_fedavg_distributed_pytorch.sh  # MPI launch script
│           ├── gpu_mapping.yaml             # Process-to-GPU topology configuration
│           ├── GPU_MAPPING.md               # Guide for multi-GPU / multi-node mapping
│           └── mpi_host_file                # MPI host configuration
├── scripts/
│   ├── aws/                                 # AWS sync scripts
│   └── ci/                                  # FedML CI & environment setup scripts (run from repo root)
├── requirements.txt                         # Python package dependencies
└── LICENSE                                  # Apache-2.0 License
```

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/samguohe/fedmea.git
cd fedmea
```

### 2. Create Conda Environment & Install Dependencies
We recommend using Conda on Linux with MPI support (see also [`scripts/ci/CI-install.sh`](scripts/ci/CI-install.sh)):

```bash
conda create -n fedmea python=3.7.4
conda activate fedmea

# Install PyTorch & TorchVision (adjust CUDA version to match your environment)
conda install pytorch torchvision -c pytorch

# Install MPI & core scientific packages
conda install -c anaconda mpi4py
conda install scikit-learn numpy h5py setproctitle networkx tqdm

# Install experiment tracking & remaining dependencies
pip install wandb psutil
pip install -r requirements.txt
```

> **Note:** This repository integrates with the [FedML](https://github.com/FedML-AI/FedML) framework. Please ensure your datasets (`fmnist`, `svhn`, `cifar10`, `cinic10`) and corresponding FedML `data_preprocessing` / `model` modules are available in your Python path and specify `--data_dir` accordingly.

---

## Quick Start

### Step 1: Configure GPU Mapping
Edit `fedml_experiments/distributed/fedmea/gpu_mapping.yaml` to map MPI processes (1 server + `client_num_per_round` clients) to your machine's hostname and GPUs. See [`GPU_MAPPING.md`](fedml_experiments/distributed/fedmea/GPU_MAPPING.md) for details.

For example, for 10 clients + 1 server (11 total MPI processes) on a single 4-GPU machine named `host1`:
```yaml
mapping_config2_11:
    host1: [3, 3, 3, 2]
```

### Step 2: Run FedMEA
Navigate to the FedMEA experiment directory and launch distributed training and test-time adaptation via `mpirun`:

```bash
cd fedml_experiments/distributed/fedmea
hostname > mpi_host_file

# Example: Run FedMEA on CIFAR-10 with 10 clients (1 server + 10 clients = 11 processes)
mpirun -np 11 -hostfile ./mpi_host_file python3 ./main_fedavg.py \
  --function fedmea \
  --dataset cifar10 \
  --model cnn \
  --data_dir /path/to/your/data \
  --partition_method hetero \
  --partition_alpha 0.1 \
  --client_num_in_total 10 \
  --client_num_per_round 10 \
  --comm_round 50 \
  --epochs 10 \
  --batch_size 32 \
  --client_optimizer sgd \
  --lr 0.1 \
  --tta_lr 0.01 \
  --tta_epochs 10 \
  --tta_ratio 0.5 \
  --gpu_mapping_file gpu_mapping.yaml \
  --gpu_mapping_key mapping_config2_11 \
  --seed 0
```

Alternatively, you can launch experiments using the provided shell wrapper:
```bash
sh run_fedavg_distributed_pytorch.sh 10 10 cnn hetero 50 10 32 0.1 cifar10 /path/to/your/data sgd 0
```

> **WandB Logging:** `main_fedavg.py` logs training and test metrics to [Weights & Biases](https://wandb.ai/). Run `wandb login` beforehand, or set `export WANDB_MODE=offline` to log locally without an internet connection.

---

## Key Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--function` | `fedmea` | Federated algorithm to execute (`fedmea`, `fedavg`, etc.). |
| `--dataset` | `cifar10` | Benchmark dataset (`fmnist`, `svhn`, `cifar10`, `cinic10`). |
| `--model` | `resnet8` | Backbone architecture (`cnn`, `resnet8`, `resnet18`, `resnet18_gn`, etc.). |
| `--data_dir` | — | Path to the root dataset directory. |
| `--partition_method` | `hetero` | Data partitioning strategy (`hetero` for non-IID, `homo` for IID). |
| `--partition_alpha` | `0.1` | Dirichlet concentration parameter $\alpha$ for non-IID partitioning. |
| `--client_num_in_total` | `20` | Total number of federated clients $K$ (paper setting: `10`). |
| `--client_num_per_round` | `8` | Number of participating clients per round (paper setting: `10`). |
| `--comm_round` | `52` | Number of global communication rounds $T$ (paper ResNet-18 setting: `50`). |
| `--epochs` | `40` | Number of local training epochs per communication round. |
| `--batch_size` | `32` | Mini-batch size for local training. |
| `--lr` | `0.1` | Learning rate for local SGD optimization (`0.01` for ResNet-18). |
| `--tta_lr` | `0.001` | Learning rate for Adam during Test-Time Adaptation (paper setting: `0.01`). |
| `--tta_wd` | `0.0001` | Weight decay during Test-Time Adaptation. |
| `--tta_epochs` | `10` | Number of adaptation epochs $T_a$ for updating ensemble weights $\mathbf{a}$. |
| `--tta_ratio` | `0.5` | Ratio of unlabeled test data used during the TTA phase (e.g., `0.1`–`1.0`). |
| `--tta_round` | `2` | Starting communication round to trigger TTA evaluation. |
| `--gpu_mapping_file` | `gpu_mapping.yaml` | Path to the YAML file specifying GPU process allocation. |
| `--gpu_mapping_key` | `mapping_234` | Key inside `gpu_mapping.yaml` corresponding to your hardware setup. |
| `--seed` | `0` | Random seed for reproducibility. |

---

## Citation

If you find this work or codebase useful for your research, please consider citing our paper:

```bibtex
@article{guo2026fedmea,
  title   = {A multi-expert adaptive framework for test-time personalization in federated learning},
  author  = {Guo, Sanchuan and Chen, Zongyi and Li, Chaozhuo and Zhang, Yichi and Zhang, Xi},
  journal = {Information Processing \& Management},
  volume  = {63},
  pages   = {104969},
  year    = {2026},
  issn    = {0306-4573},
  doi     = {10.1016/j.ipm.2026.104969},
  url     = {https://www.sciencedirect.com/science/article/abs/pii/S0306457326003602}
}
```

---

## Acknowledgements

- This work is supported by the **National Key Research and Development Program of China (No. 2023YFC3303800)**.
- The codebase is built upon the open-source [FedML](https://github.com/FedML-AI/FedML) framework. We thank the FedML community for their foundational work.

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
