# MAESTRO Supervised Baseline

This repo trains small CNNs on MNIST-like datasets with injected label and image noise to sanity‑check learnability before adding curriculum or RL teachers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## Run a single experiment

```bash
source .venv/bin/activate
python -m maestro.training.train_supervised --config configs/experiments/mnist_small_cnn.yaml
```

Each run trains two variants by default: a clean dataset and a noisy mixed-difficulty dataset. Results are written under `results/<dataset>/<model>/<variant>/<run_id>.json` and, for the noisy variant, include per-difficulty accuracies (easy/medium/hard) and their macro average.

## Run all baselines across GPUs (tmux)

```bash
./scripts/run_all_baselines.sh "0 1" configs/experiments/*.yaml
```

Each config runs in its own tmux session (`exp_<name>`), bound to a single GPU via `CUDA_VISIBLE_DEVICES`. The script installs dependencies into `.venv`, waits for all sessions to finish, then aggregates results:

```bash
python scripts/collect_results.py
```

The summary CSV (with a `variant` column) is written to `results/summary.csv`.
