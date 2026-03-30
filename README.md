# MAESTRO

Code and paper source for the MAESTRO project and the accompanying paper, "Learning to Teach for Distributional Robustness: Universal Curriculum Design Across Tasks and Datasets via Reinforcement Learning."

MAESTRO (Markovian, Architecture-Agnostic, Equitable Scheduling for Task-Robust Optimization) is a reinforcement-learning teacher that controls three levers during supervised student training: group mixture weights, learning rate, and budget usage. This repository contains the core benchmark used in the paper, baseline curriculum methods, MAESTRO meta-training code, checkpoint-search utilities, and the paper sources.

## What Is In This Release

- `maestro/`: datasets, models, RL teacher components, and training/evaluation entry points.
- `configs/experiments/`: YAML configs for the benchmark tasks.
- `scripts/`: launchers for baselines, MAESTRO meta-training, checkpoint search, result aggregation, and appendix analyses.
- `paper/`: main manuscript and paper-specific result sections.
- `papers/`: auxiliary paper assets and dataset-figure helpers.

Generated artifacts such as downloaded data, checkpoints, raw result directories, tmux logs, Weights & Biases runs, and large transfer-study outputs are local run products rather than part of the minimal source release.

## Benchmark Tasks

| Task | Dataset(s) | Student model | Default config(s) |
| --- | --- | --- | --- |
| Classification | MNIST, Fashion-MNIST, KMNIST, CIFAR-10 | `small_cnn` | `configs/experiments/*_small_cnn.yaml` |
| Detection | Synthetic Shapes | `tiny_yolo` | `configs/experiments/shapes_*_tiny_yolo.yaml` |
| NER | ATIS Mini | `bilstm_tagger` | `configs/experiments/atis_mini_bilstm.yaml` |

The paper benchmark compares standard training, fixed curriculum baselines, adaptive baseline schedulers, and MAESTRO on subgroup-aware noisy variants of these tasks.

## Environment Setup

The core benchmark assumes Linux, `bash`, and Python 3.10+. Single runs can be done on CPU, but paper-scale sweeps and MAESTRO meta-training expect CUDA GPUs. Multi-run launchers also assume `tmux`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

- MNIST-family datasets and CIFAR-10 are downloaded automatically through `torchvision`.
- ATIS Mini is prepared automatically on first use if the expected files are missing.
- Optional extras for the YOLOv8 transfer study and optional experiment logging are installed separately:

```bash
python -m pip install ultralytics opencv-python wandb
```

## Quick Start

- Classification sanity check:

```bash
python -m maestro.training.train_supervised --config configs/experiments/mnist_small_cnn.yaml
```

- Synthetic detection baseline:

```bash
python -m maestro.training.train_shapes_detection --config configs/experiments/shapes_noisy_tiny_yolo.yaml
```

- ATIS Mini NER baseline:

```bash
python -m maestro.training.train_ner --config configs/experiments/atis_mini_bilstm.yaml
```

Results are written under `results/<dataset>/<model>/<variant_or_variant_curriculum>/`.

## Main Reproduction Workflows

1. Run the supervised benchmark baselines across all tasks:

```bash
./scripts/run_all_experiments.sh "0 1"
```

2. Run the noisy standard baselines used for curriculum comparisons:

```bash
./scripts/run_baseline_standard.sh "0 1"
```

3. Run the fixed/adaptive curriculum baselines:

```bash
./scripts/run_baseline_curriculums.sh "0 1"
```

4. Meta-train a multitask MAESTRO teacher:

```bash
./scripts/train_maestro.sh "0 1 2"
```

Steps 5 through 8 require a saved MAESTRO checkpoint. Export `MAESTRO_POLICY_PATH=/path/to/maestro_policy_*.pt` before running those evaluation scripts.

5. Evaluate a saved MAESTRO policy across the benchmark seeds and baselines:

```bash
./scripts/run_curriculums.sh "0 1 2" 0 30
```

6. Search MAESTRO checkpoints and evaluation profiles for strong operating points:

```bash
python scripts/run_maestro_search.py --gpu-ids "0 1 2" --run-dirs results/maestro_meta_training/<run_dir>
```

7. Run the additional paper diagnostics and appendix sweeps:

```bash
./scripts/run_additional_experiments.sh "0 1 2"
```

8. Run the selected-checkpoint invariance and budget sweeps:

```bash
./scripts/run_selected_checkpoint_eval_sweeps.sh "0 1 2"
```

## Summaries And Outputs

- Aggregate benchmark outputs:

```bash
python scripts/collect_all_results.py
```

- Aggregate curriculum evaluations:

```bash
python scripts/collect_curriculum_results.py --results-dir curriculum_results
python scripts/analyze_curriculum_results.py --results-dir curriculum_results --out-dir curriculum_results --write-summary
```

- Single-run training writes JSON summaries and history plots into the relevant `results/` subdirectory.
- Curriculum evaluation sweeps write into `curriculum_results/` by default, or into `MAESTRO_RESULTS_ROOT` when that environment variable is set by a launcher script.

## Paper And Transfer Artifacts

- Main manuscript: `paper/main.tex`
- Main benchmark results section: `paper/results_section.tex`
- Appendix tables: `paper/results_appendix.tex`
- Additional evaluation writeup: `paper/additional_eval_report.tex`
- YOLOv8 transfer writeup: `paper/yolov8_transfer_report.md`

The optional YOLOv8 transfer experiment is driven by `scripts/run_yolov8_quantile_experiment.py`. That path requires `ultralytics`, an external YOLO-format dataset, and explicit path overrides when run outside the original lab environment, since some defaults in that script point to local study paths.

## Notes

- This is a research code release, not a packaged library.
- The canonical interfaces are the YAML configs in `configs/experiments/` and the CLI entry points in `maestro/training/` and `scripts/`.
- Some paper-era utilities assume a multi-GPU Linux environment and are most practical to run through the provided shell launchers.

## License

This repository is released under the MIT License. See `LICENSE`.
