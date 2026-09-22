# DcRank: Deconfounded Counterfactual Stock Ranking under Market Confounding

This repository contains a PyTorch implementation of **DcRank**, a stock ranking model for deconfounded counterfactual learning under market confounding.

## Overview

![DcRank workflow](workflow.jpg)

## Repository Structure

```text
.
├── dashboard.py          # Training, evaluation, and metric dashboard entry point
├── dashboard.html        # Browser dashboard UI
├── dataset.py            # Dataset loading, window generation, scaling, and splits
├── evaluator.py          # Ranking and portfolio metrics
├── model.py              # Model selector and market-specific model dimensions
├── models/
│   ├── DcRank.py         # DcRank model implementation
│   └── config.py         # Market-specific loss weights
├── data/
│   ├── CSI500/
│   ├── Nikkei/
│   └── snp500/
└── figs/
    └── workflow.png
```

## Requirements

Recommended environment:

- Python 3.9+
- PyTorch
- PyTorch Geometric
- NumPy
- NetworkX
- empyrical
- prefetch-generator

Install the Python dependencies with:

```bash
pip install numpy networkx empyrical prefetch-generator torch torch-geometric
```

If you use CUDA, install the PyTorch and PyTorch Geometric builds that match your local CUDA version. See the official PyTorch and PyTorch Geometric installation pages for the correct wheel commands.

## Datasets

The datasets are expected under the local `data/` directory. This workspace already contains the following markets:

```text
data/
├── CSI500/
│   ├── eod_data.npy
│   ├── gt_data.npy
│   ├── mask_data.npy
│   ├── price_data.npy
│   └── relation/
│       ├── CSI500_industry_adj_matrix.npy
│       └── CSI500_tickers.csv
├── Nikkei/
│   ├── eod_data.npy
│   ├── gt_data.npy
│   ├── mask_data.npy
│   ├── price_data.npy
│   └── relation/
│       ├── Nikkei_File.txt
│       └── Nikkei_tickers.csv
└── snp500/
    ├── eod_data.npy
    ├── gt_data.npy
    ├── mask_data.npy
    ├── price_data.npy
    └── relation/
        ├── snp500_File.txt
        └── snp500_tickers.csv
```

Supported `--market_name` values in the current local data are:

- `CSI500`
- `Nikkei`
- `snp500`

## Usage

Run training and evaluation with the default market, `Nikkei`:

```bash
python dashboard.py
```

Run on another local market:

```bash
python dashboard.py --market_name CSI500
python dashboard.py --market_name snp500
```

During training, the script starts a local dashboard server. Open the printed URL in your browser, usually:

```text
http://localhost:8765/
```

### Common Options

```bash
python dashboard.py \
  --market_name Nikkei \
  --epochs 5 \
  --learning_rate 0.0005 \
  --input_window 16 \
  --output_window 1 \
  --scaler_type none \
  --dashboard_port 8765
```

Useful arguments:

- `--market_name`: dataset to use. Current local options are `CSI500`, `Nikkei`, and `snp500`.
- `--epochs`: number of training epochs.
- `--learning_rate`: Adam optimizer learning rate.
- `--input_window`: historical lookback window length.
- `--output_window`: prediction horizon length.
- `--scaler_type`: `none` or `standard`.
- `--train_subset_ratio`: train on a fraction of the training split, useful for quick checks.
- `--dashboard_host`: dashboard bind address.
- `--dashboard_port`: dashboard port.
- `--save_best_weight_path`: optional output path for the best checkpoint.

Example quick smoke test:

```bash
python dashboard.py --market_name Nikkei --epochs 1 --train_subset_ratio 0.05
```

Example saving the best model weights:

```bash
python dashboard.py --market_name CSI500 --epochs 10 --save_best_weight_path checkpoints/CSI500_dcrank_best.pt
```
