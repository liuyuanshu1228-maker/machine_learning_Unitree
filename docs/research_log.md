# Research development log

Records what was actually done, when, and why. Times are local system time of the
development machine as reported by `date` and by Git commit timestamps. Milestone labels
(Day 01 to Day 07) are development stages, not calendar days; several milestones may
share a calendar date.

AI assistance: this project was developed with an AI coding assistant (Claude, Anthropic)
working under the project owner's direction. Commits carry an `Assisted-by` trailer.
What the project owner has independently reviewed or validated is recorded in
`report/REPORT.md` (section "AI-assisted development").

---

## Day 01: Research foundation

### Environment inspection (actual)
- Execution host: Ubuntu 22.04.5 LTS Linux VM on the project owner's laptop,
  4 logical CPUs (host CPU: Intel Core i7-13650HX), 5.8 GiB RAM, **no GPU**.
- Python 3.10.12, isolated `venv`.
- Network restrictions encountered:
  - The default PyPI `torch` wheel (CUDA build, ~900 MB) did not download within the
    shell's 3-minute command limit. Installed the CPU-only wheels
    (`torch==2.9.1+cpu`, `torchvision==0.24.1+cpu`) from the PyTorch CPU index instead.
  - The CIFAR-10 host (`www.cs.toronto.edu`) is not reachable from the execution
    environment, so the archive must be placed in `data/` manually
    (see `METHODOLOGY.md`, section 3).
- Long-running processes are not allowed to outlive a single command (about 3 min),
  so **all training must be resumable from checkpoints** and is run in chunks.
  This constraint shaped the training code design.

### Compute probe (actual, throwaway script, not part of results)
Measured training throughput (batch 128, 4 threads) and batch-1 inference latency
with random inputs to size the model family:

| Candidate | Params | Est. train time / 45k-image epoch | Batch-1 latency |
|---|---|---|---|
| Small CNN (width 32) | 95k | ~28 s | ~0.6 ms |
| ResNet-18, width 16 | 0.70 M | ~80 s | ~2.1 ms |
| ResNet-18, width 32 | 2.80 M | ~207 s | ~3.3 ms |
| ResNet-18 (standard, width 64) | 11.2 M | ~566 s | ~7.3 ms |
| ResNet-50 (CIFAR stem) | 23.5 M | ~1949 s | ~22.6 ms |
| MobileNetV3-Small | 1.5 M | ~37 s | ~2.7 ms |

Decision: ResNet-50 (about 33 min per epoch) and standard ResNet-18 (about 9.5 min per
epoch) cannot be trained from scratch within the compute budget, and pretrained
weights cannot be downloaded. The model family is therefore Small CNN (light),
ResNet-18 width 16 (medium) and ResNet-18 width 32 (heavy). MobileNetV3-Small was not
chosen as the light model: at 32x32 input it was slower than the small CNN on this CPU,
so it would not serve as a cheap probe.

### Dataset acquisition (actual)
- The project owner downloaded `cifar-10-python.tar.gz` manually into `data/`, because
  the dataset host is blocked from the execution environment. MD5 verified:
  `c58f30108f718f92721af3b95e74349a`.

---

## Day 02: Machine learning foundation

### Smoke run
`prepare_data.py --mode smoke` followed by one-epoch training of all three tiers on
1,000 images completed without errors (accuracies near chance, as expected).

### Quick-mode baseline training (actual, single seed)
Partitions: train 40,000 / val 5,000 / sched_train 4,000 / sched_val 1,000 (from CIFAR
train), test 10,000 (CIFAR test). Normalisation statistics computed on the train
partition only. Training ran in about 160 s chunks with exact checkpoint resumption.

| Tier | Params | Epochs | Best val acc | Train wall time |
|---|---|---|---|---|
| light (SmallCNN-32) | 94,762 | 15 | 0.7986 | 224 s |
| medium (ResNet18-w16) | 701,466 | 12 | 0.8672 | 504 s |
| heavy (ResNet18-w32) | 2,797,610 | 10 | 0.8738 | 1,344 s |

Clean test set (`results/quick/baselines/model_metrics.csv`):

| Tier | Accuracy | Macro F1 | ECE | Median / P95 latency, 4 threads |
|---|---|---|---|---|
| light | 0.7981 | 0.7967 | 0.018 | 0.21 / 0.28 ms |
| medium | 0.8661 | 0.8654 | 0.022 | 0.95 / 1.23 ms |
| heavy | 0.8792 | 0.8784 | 0.025 | 2.83 / 4.49 ms |

Observations:
- The heavy model is only 1.3 points more accurate than medium on clean data while
  costing about 3x the median latency and 4x the parameters. Under the compute budget
  the heavy model was trained for fewer epochs (10 vs 12), so this gap is partly an
  artefact of training budget, not only of architecture. It is a limitation of the
  quick mode, not a general claim about ResNet width.
- All three models are reasonably calibrated on clean data (ECE < 0.03), with
  calibration slightly worse for the larger models, in the direction reported by
  Guo et al. (2017).
- Light-model validation loss fluctuated strongly in early epochs (high learning rate
  in the one-cycle warm-up) and converged by the end.
