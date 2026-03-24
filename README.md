# FedBalance: Robust Federated Learning via Adaptive Stratified Sampling and Calibrated Aggregation

**Repository:** https://github.com/nathanielkang/FedBalance  

This directory contains the implementation of **FedBalance**, a three-stage correction pipeline for federated learning under statistical heterogeneity. FedBalance addresses the *Heterogeneity Trilemma* through:

1. **Stage I — Stratified UCB Client Selection**: Class-based stratification with Upper Confidence Bound scoring
2. **Stage II — Diversity-Weighted Aggregation**: Calibration weighting combining class diversity and dataset size
3. **Stage III — Importance-Weighted Local Training**: Inverse-frequency reweighting to align local objectives with the global distribution

## Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU (recommended: NVIDIA A5000 or equivalent)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

```
code/
├── main.py                          # Entry point: argument parsing, training loop
├── requirements.txt                 # Python dependencies
├── data/
│   ├── client.py                    # Client class: local training, label distribution
│   └── server.py                    # Server class: FedAvg aggregation
├── models/
│   └── neural_networks.py           # Model architectures (CNN, MLP, embedding)
├── strategies/
│   └── federated_strategies.py      # FL strategies: FedBalance, FedAvg, FedProx,
│                                    #   SCAFFOLD, MOON, FedNova, Fed-CO2, FedFed
└── utils/
    ├── data_loader.py               # Dataset loading (CIFAR-10/100, MNIST, SVHN,
    │                                #   Adult, Covertype, AG News, Shakespeare)
    ├── evaluation.py                # Test loss/accuracy evaluation, early stopping
    ├── losses.py                    # FedBalance class-balanced loss
    └── preprocess_celeba.py         # CelebA preprocessing script
```

## Supported Datasets

| Dataset    | Modality | Classes | Source |
|------------|----------|---------|--------|
| CIFAR-10   | Image    | 10      | torchvision |
| CIFAR-100  | Image    | 100     | torchvision |
| MNIST      | Image    | 10      | torchvision |
| SVHN       | Image    | 10      | torchvision |
| Adult      | Tabular  | 2       | UCI ML Repository |
| Covertype  | Tabular  | 7       | UCI ML Repository |
| AG News    | Text     | 4       | Built-in loader |

## Usage

### Running FedBalance

```bash
python main.py \
    --dataset cifar10 \
    --dataset cifar10 \
    --strategy fedbalance \
    --num_clients 300 \
    --frac 0.1 \
    --local_epochs 5 \
    --rounds 1000 \
    --alpha 0.1 \
    --fedbalance_alpha 0.55 \
    --gamma 1.5 \
    --n_min 10 \
    --lr 0.005 \
    --gpu 0
```

### Running Baselines

```bash
# FedAvg
python main.py --dataset cifar10 --strategy fedavg --rounds 1000

# FedProx (mu = 0.01)
python main.py --dataset cifar10 --strategy fedprox --mu 0.01 --rounds 1000

# SCAFFOLD
python main.py --dataset cifar10 --strategy scaffold --rounds 1000

# MOON
python main.py --dataset cifar10 --strategy moon --rounds 1000

# FedNova
python main.py --dataset cifar10 --strategy fednova --rounds 1000
```

### Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--strategy` | FL strategy: fedbalance, fedavg, fedprox, scaffold, moon, fednova, fedco2, fedfed | fedavg |
| `--dataset` | Dataset name | cifar10 |
| `--num_clients` | Total number of clients | 300 |
| `--frac` | Fraction of clients per round | 0.1 |
| `--rounds` | Communication rounds | 1000 |
| `--local_epochs` | Local training epochs | 5 |
| `--alpha` | Dirichlet concentration (lower = more heterogeneous) | 0.1 |
| `--fedbalance_alpha` | Calibration balance parameter (alpha_w) | 0.5 |
| `--gamma` | UCB exploration parameter | 1.5 |
| `--n_min` | Minimum samples for class eligibility | 5 |
| `--lr` | Learning rate | 0.005 |

## Non-IID Data Simulation

Data heterogeneity is simulated using **Dirichlet distribution** partitioning with concentration parameter `alpha`. Lower values create more skewed distributions:
- `alpha = 0.1`: Extreme heterogeneity (most experiments)
- `alpha = 0.5`: Moderate heterogeneity
- `alpha = 1.0`: Mild heterogeneity

Quantity skew is imposed via **power-law distribution** (~10x ratio between largest and smallest clients).

## Citation

If you use this code, please cite:

```bibtex
@article{kang2026fedbalance,
  title={FedBalance: Robust Federated Learning via Adaptive Stratified Sampling 
         and Calibrated Aggregation under Statistical Heterogeneity},
  author={Kang, Nathaniel and Im, Jongho},
  journal={Pattern Recognition},
  year={2026},
  publisher={Elsevier}
}
```

## License

This project is for academic research purposes.
