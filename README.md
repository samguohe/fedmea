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
[Results](#results) •
[Repository Structure](#repository-structure) •
[Installation](#installation) •
[Quick Start](#quick-start) •
[Citation](#citation)

</div>

<div align="center">
  <img src="assets/overview.png" alt="Overview of the FedMEA Framework" width="95%">
  <br>
  <em>Overview of the FedMEA framework: client-side local training, server-side decoupled classification-layer clustering for expert model extraction, and self-supervised test-time adaptation.</em>
</div>

---

## Overview

Official implementation of [**"A multi-expert adaptive framework for test-time personalization in federated learning"**](https://www.sciencedirect.com/science/article/abs/pii/S0306457326003602) (*Information Processing & Management*, Vol. 63, 2026, Article 104969).

To address client data heterogeneity (non-IID) and unseen test-time label distribution shifts in Federated Learning (FL), **FedMEA** decouples training and inference into two lightweight stages:

- **Decoupled Expert Extraction (Training):** Clusters clients in Round 1 using only their **classification-layer parameters** via Mean-Shift (no pre-set cluster number $K$, no gradient/data sharing) and performs intra-cluster aggregation to distill $M$ specialized expert models.
- **Self-Supervised Multi-Expert Ensemble (Test-Time Adaptation):** Dynamically optimizes an $M$-dimensional ensemble weight vector over frozen expert models by maximizing prediction stability across augmented views of unlabeled test data—requiring **no labels**, **no prior distribution knowledge**, and **no backbone backpropagation**.
- **Efficient & Scalable:** Effective with as little as **10%** unlabeled test data during episodic TTA, while preserving standard inference efficiency afterward.

---

## Results

Evaluated on **FMNIST**, **SVHN**, **CIFAR-10**, and **CINIC-10** (5 independent runs), FedMEA improves average global generalization accuracy by **+26.3%** over FedAvg and **+26.5%** over FedProx while maintaining competitive local personalization. It also demonstrates strong robustness under Dirichlet non-IID ($\alpha = 0.1$) and scales effectively to deeper architectures such as **ResNet-18** (see our [paper](https://www.sciencedirect.com/science/article/abs/pii/S0306457326003602) for complete experimental results and ablation studies).

<div align="center">
  <img src="assets/results_comparison.png" alt="Generalization Test Accuracy Comparison" width="75%">
  <br>
  <em>Generalization test accuracy (%) comparison of FedMEA against FedAvg and FedProx across four benchmarks.</em>
</div>

---

## Repository Structure

Built upon the [FedML](https://github.com/FedML-AI/FedML) distributed framework:

```text
fedmea/
├── assets/                                  # Figures for README
├── docs/                                    # Legacy FedML documentation
├── fedml_api/
│   └── distributed/
│       ├── fedmea/                          # Core FedMEA implementation (clustering, aggregation & TTA)
│       ├── fedavg/                          # Baseline FedAvg implementation
│       └── utils/                           # GPU mapping & IP utilities
├── fedml_core/                              # FedML core distributed & non-IID partitioning modules
├── fedml_experiments/
│   └── distributed/
│       └── fedmea/                          # Experiment entry points (main_fedavg.py, gpu_mapping.yaml, etc.)
├── scripts/
│   ├── aws/                                 # AWS sync scripts
│   └── ci/                                  # FedML CI & setup scripts (run from repo root)
├── requirements.txt                         # Python dependencies
└── LICENSE                                  # Apache-2.0 License
```

---

## Installation

```bash
git clone https://github.com/samguohe/fedmea.git
cd fedmea

conda create -n fedmea python=3.7.4
conda activate fedmea

# Install PyTorch & TorchVision (adjust CUDA version to match your environment)
conda install pytorch torchvision -c pytorch

# Install MPI & dependencies
conda install -c anaconda mpi4py
conda install scikit-learn numpy h5py setproctitle networkx tqdm
pip install wandb psutil
pip install -r requirements.txt
```

> **Note:** Ensure your datasets (`fmnist`, `svhn`, `cifar10`, `cinic10`) and corresponding FedML `data_preprocessing` / `model` modules are available in your Python path, and pass `--data_dir` accordingly.

---

## Quick Start

### 1. Configure GPU Mapping
Edit `fedml_experiments/distributed/fedmea/gpu_mapping.yaml` to map MPI processes (1 server + `client_num_per_round` clients) to your machine's hostname and GPUs (see [`GPU_MAPPING.md`](fedml_experiments/distributed/fedmea/GPU_MAPPING.md)). Example for 10 clients + 1 server on a 4-GPU host:

```yaml
mapping_config2_11:
    host1: [3, 3, 3, 2]
```

### 2. Run FedMEA
```bash
cd fedml_experiments/distributed/fedmea
hostname > mpi_host_file

# Run FedMEA on CIFAR-10 with 10 clients (1 server + 10 clients = 11 processes)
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

> **WandB Logging:** Run `wandb login` beforehand, or set `export WANDB_MODE=offline` for local offline logging.

### Key Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--function` | `fedmea` | Algorithm to run (`fedmea`, `fedavg`, etc.). |
| `--dataset` | `cifar10` | Dataset (`fmnist`, `svhn`, `cifar10`, `cinic10`). |
| `--model` | `resnet8` | Backbone (`cnn`, `resnet8`, `resnet18`, `resnet18_gn`, etc.). |
| `--partition_method` / `--partition_alpha` | `hetero` / `0.1` | Non-IID partitioning strategy and Dirichlet $\alpha$. |
| `--client_num_in_total` / `--client_num_per_round` | `20` / `8` | Total clients $K$ and active clients per round (paper: `10` / `10`). |
| `--comm_round` / `--epochs` / `--lr` | `52` / `40` / `0.1` | Global rounds, local epochs, and local SGD learning rate. |
| `--tta_lr` / `--tta_epochs` / `--tta_ratio` | `0.001` / `10` / `0.5` | TTA Adam learning rate, epochs, and unlabeled test data ratio. |
| `--gpu_mapping_file` / `--gpu_mapping_key` | `gpu_mapping.yaml` | GPU allocation YAML file and key. |

---

## Citation

If you find this work helpful, please consider citing our paper:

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

## Acknowledgements & License

- Supported by the **National Key Research and Development Program of China (No. 2023YFC3303800)**.
- Built upon the open-source [FedML](https://github.com/FedML-AI/FedML) framework.
- Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
