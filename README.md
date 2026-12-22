# FedBalance

**One federated round should estimate the class-balanced risk, not the size-weighted risk of whoever happened to join.**

FedBalance locks three parts of a partial-participation round to that target. Class-stratified selection with an upper-confidence score fills the cohort. Inverse-count local weights train each client against equal class weights. Diversity-size mixing then combines the returned models. Clients send a class-count histogram once; the server caches it for later rounds.

<p align="center">
  <a href="#the-picture"><strong>The picture</strong></a>
  &nbsp;·&nbsp;
  <a href="#one-round"><strong>One round</strong></a>
  &nbsp;·&nbsp;
  <a href="#accuracy"><strong>Accuracy</strong></a>
  &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a>
  &nbsp;·&nbsp;
  <a href="#layout"><strong>Layout</strong></a>
</p>

## The picture

A size-weighted round can omit the rare class, train on a skewed local loss, and dilute the rare update. FedBalance covers the rare class, reweights the local loss, and mixes toward equal class weights.

<p align="center">
  <img src="docs/figures/fig_motivation.png" alt="One partial-participation round under coverage miss, size-weighted mixing, and class-balanced alignment" width="94%">
</p>

## One round

The selector visits the least-covered stratum and ranks eligible clients by the upper-confidence score. Clients train with normalized inverse-count losses. The server mixes returned models with floored diversity-size weights.

<p align="center">
  <img src="docs/figures/fig_framework.png" alt="FedBalance round: cohort coverage, cached class counts, inverse-count local training, and calibrated mixing" width="96%">
</p>

## Accuracy

Mean test accuracy under Dirichlet label skew. FedBalance is the green bar on each benchmark.

<p align="center">
  <img src="docs/figures/fig_results.png" alt="Mean test accuracy of FedAvg and FedBalance on seven classification benchmarks" width="92%">
</p>

## Quick start

Python 3.8+ and PyTorch 1.9+ are enough. A CUDA GPU is recommended.

```bash
pip install -r requirements.txt
python main.py --help
```

CIFAR-10 run with the shared protocol of 300 clients, 10% participation, and Dirichlet concentration 0.1:

```bash
python main.py --dataset cifar10 --strategy fedbalance --num_clients 300 --participation_rate 0.1 --local_epochs 5 --rounds 1000 --dirichlet_alpha 0.1 --fedbalance_alpha 0.45 --gamma 1.5 --n_min 10 --lr 0.005 --gpu_id 0
```

FedAvg on the same split:

```bash
python main.py --dataset cifar10 --strategy fedavg --num_clients 300 --participation_rate 0.1 --local_epochs 5 --rounds 1000 --dirichlet_alpha 0.1 --lr 0.005 --gpu_id 0
```

Selectable strategies are `fedavg`, `fedprox`, `moon`, `fedbalance`, `fednova`, `fedco2`, and `fedfed`. Dataset names are `mnist`, `cifar10`, `cifar100`, `svhn`, `adult`, `covertype`, and `ag_news`.

| Flag | Role | Default |
|------|------|---------|
| `--strategy` | Training rule | `all` |
| `--dataset` | Benchmark name | `mnist` |
| `--num_clients` | Clients in the federation | `10` |
| `--participation_rate` | Fraction sampled each round | `0.1` |
| `--rounds` | Communication rounds | `5` |
| `--local_epochs` | Local epochs | `5` |
| `--dirichlet_alpha` | Label-skew concentration | `0.1` |
| `--fedbalance_alpha` | Diversity-size mix weight | `0.5` |
| `--gamma` | Upper-confidence exploration | `1.0` |
| `--n_min` | Minimum samples for class eligibility | `1` |
| `--lr` | Local learning rate | `0.001` |
| `--gpu_id` | GPU index, or `-1` for every visible GPU | `-1` |

Per-benchmark learning rates and FedBalance constants used in the reported comparison:

| Dataset | Learning rate | `n_min` | `gamma` | `fedbalance_alpha` |
|---------|---------------|---------|---------|--------------------|
| CIFAR-10 | `5e-3` | 10 | 1.50 | 0.45 |
| CIFAR-100 | `5e-3` | 5 | 1.80 | 0.55 |
| MNIST | `5e-3` | 5 | 1.20 | 0.50 |
| SVHN | `5e-3` | 10 | 1.50 | 0.50 |
| Adult | `5e-3` | 10 | 1.50 | 0.60 |
| Covertype | `1e-3` | 8 | 1.50 | 0.50 |
| AG News | `1e-2` | 5 | 1.20 | 0.55 |

## Layout

```
main.py                 entry point and training loop
requirements.txt        Python dependencies
data/client.py          local training
data/server.py          server loop
models/                 network definitions
strategies/             FedBalance and comparison trainers
utils/                  loaders, losses, evaluation
docs/figures/           figures used on this page
```

Datasets download into `data/` on first use. Training logs stay in the working directory.
