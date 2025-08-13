# pFedLIA, FedAvg, FeSEM in Flower (Simulation)

This repo provides **runnable Flower simulations** for three strategies:
- **FedAvg** (baseline)
- **FeSEM** (gradient-similarity clustering, k known)
- **pFedLIA** (Lazy Influence Approximation + clustering once, then per-cluster FedAvg)

It supports configurable **dataset**, **model**, **rounds**, **clients**, **fraction**, **warmup**, etc., plus **plots** of accuracy and **per-round time**.

> Built from the paper: *Lazy But Effective: Collaborative Personalized Federated Learning with Heterogeneous Data* (pFedLIA).

## Quickstart

1) Create a fresh Python env and install deps:
```bash
pip install -r requirements.txt
```

2) Run a baseline (FedAvg):
```bash
python run_experiment.py --strategy fedavg --dataset cifar10 --model resnet18 --num-clients 50 --num-rounds 50
```

3) Run FeSEM (set `--k 5` for number of clusters):
```bash
python run_experiment.py --strategy fesm --dataset cifar10 --model resnet18 --num-clients 50 --num-rounds 50 --k 5 --warmup-rounds 10
```

4) Run pFedLIA (centralized clustering with OPTICS after warmup):
```bash
python run_experiment.py --strategy pfedlia --dataset cifar10 --model resnet18 --num-clients 50 --num-rounds 50 --warmup-rounds 10 --lia-local-epochs 2 --lia-max-peers 50
```

5) Plot results directory:
```bash
python plot_results.py --log-dir runs/last_run
```

Results (CSV and PNG) are in `runs/<timestamped_run_name>/`.

## Notes

- This uses **Flower Simulation** (single machine, in-process clients) for flexibility to orchestrate LIA/FeSEM phases.
- **pFedLIA**: After `--warmup-rounds`, we perform one **LIA phase**:
  - Every client performs **few local epochs** from the warmup model and returns its **delta**.
  - The server sends a subset/all **peer deltas** to each client, which computes **Lazy Influence Approximation**: Δ val-loss on its validation set when applying each peer delta.
  - The server builds the **influence matrix** and clusters clients using **OPTICS** (no need to set k).
  - Training continues **per cluster** using FedAvg aggregations (one model per cluster).
- **FeSEM**: After warmup, we compute **gradient/weight-update cosine similarities** (averaged over a window) and cluster via **KMeans** (`--k` required). Train per cluster thereafter.

## Datasets

- `mnist`, `fashionmnist`, `cifar10` (downloaded automatically)
- Non-IID partitioning options: `--partition pathological` or `--partition noisy`

## Reproducibility

Use `--seed` to fix splits and client sampling. All metrics are logged to CSV. 
