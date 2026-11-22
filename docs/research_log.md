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

---

## Day 03: Robustness and resource benchmarking

### Latency under thread budgets (actual; `results/quick/benchmark/latency_summary.csv`)
Median batch-1 latency in ms (300 timed calls per cell, interleaved, real test images):

| Threads | light | medium | heavy |
|---|---|---|---|
| 1 | 0.37 | 1.60 | 4.96 |
| 2 | 0.25 | 1.17 | 3.11 |
| 3 | 0.23 | 1.05 | 2.47 |
| 4 | 0.21 | 0.96 | 2.15 |

The 4-thread heavy median (2.15 ms) is lower than the Day 02 measurement (2.83 ms);
batch-1 latency on a shared VM drifts by tens of percent between runs. All system-level
experiments use the Day 03 distributions, which were measured interleaved to spread drift
across conditions.

### Deadline selection (decided here, before any selector training)
Seen deadlines D ∈ {1, 2, 4, 8} ms were chosen to fall between the measured cost levels:
at D = 1 ms only the light model fits; D = 2 ms admits medium at 2-4 threads; D = 4 ms
admits heavy at 2-4 threads but not at 1 thread; D = 8 ms admits everything. Unseen
deadlines for Day 06: {1.5, 3, 6, 12} ms. Thread budget T = 3 is held out.

### Robustness (test partition, `results/quick/robustness/condition_metrics_test.csv`)
- Mean accuracy over all 25 corrupted conditions: light 0.368, medium 0.390,
  heavy 0.406, compared with 0.798 / 0.866 / 0.879 on clean data. The clean-data
  accuracy advantage of the heavy model shrinks from +8.1 points over light to +3.8.
- **Model ranking changes with the environment (relevant to H3):** under Gaussian noise
  at severity >= 3, motion blur at severity >= 2 and low light at severity >= 2, the
  light model is the most accurate of the three. Under contrast reduction the larger
  models keep a clear advantage.
- **Calibration collapses under corruption:** mean ECE over corrupted conditions is
  0.217 (light), 0.344 (medium), 0.325 (heavy). The larger models stay confident while
  accuracy falls, so confidence-based escalation is likely to be least reliable exactly
  when inputs are degraded.
- **Corruption design limitation:** `low_light` reduces all models to 25-31% accuracy
  already at severity 1 and to near chance from severity 3, so it is much harsher than the
  other corruptions and gives little gradation. The parameters were fixed before
  evaluation and were *not* retuned after seeing test results, to avoid tuning on the
  test partition. Any future recalibration must use only the scheduler partitions.

### Static deadline-aware accuracy
With independence of latency and correctness, P(correct and on time) = acc x F(D).
At 1 thread with D = 4 ms the heavy model delivers essentially nothing on time
(median 4.96 ms) while the medium model delivers about 0.87 on clean data. This is a
direct instance of H1/H2: the most accurate model is the worst choice under that budget.

---

## Day 04: Adaptive machine learning

### Selector training data (actual)
- `sched_train`: 4,000 images x 13 seen conditions = 52,000 records; `sched_val`:
  13,000 records. Targets: measured correctness of each model (base rates on
  sched_train: light 0.380, medium 0.405, heavy 0.422, pooled over conditions).
- Measured overheads (median, ms): feature extraction + standardise + MLP decision
  ≈ 0.09; image statistics only ≈ 0.02-0.03.
- The selector script cannot finish within one command window, so each trained model is
  cached and the script resumes. Training is deterministic per seed, so resumption does
  not change results.

### Correctness-model architecture comparison (sched_val, 5 seeds, mean)
| Architecture | Val BCE | AUROC light / medium / heavy | ECE light / medium / heavy |
|---|---|---|---|
| linear (logistic) | 0.5705 | 0.774 / 0.736 / 0.734 | 0.017 / 0.009 / 0.014 |
| MLP [32] | 0.4964 | 0.816 / 0.825 / 0.826 | 0.011 / 0.014 / 0.022 |
| MLP [64, 64] | 0.4839 | 0.826 / 0.834 / 0.836 | 0.008 / 0.008 / 0.009 |
| MLP [128, 128, 128] | 0.4810 | 0.829 / 0.837 / 0.838 | 0.010 / 0.006 / 0.011 |

The non-linear models are clearly better than logistic regression (BCE 0.57 → 0.48).
Gains flatten beyond [64, 64]. [128, 128, 128] was selected by the pre-declared rule
(lowest mean validation BCE), although its advantage over [64, 64] is within about 3
standard deviations of seed noise and practically negligible. Validation loss is below
training loss because dropout (p = 0.1) is active during training.

### Decision quality on sched_val (seen budgets T ∈ {1,2,4} x D ∈ {1,2,4,8} ms, 5 seeds)
| Strategy | Utility | Deadline-aware acc | Violation rate | Mean latency |
|---|---|---|---|---|
| always light | 0.366 | 0.380 | 0.000 | 0.29 ms |
| always medium | 0.221 | 0.323 | 0.201 | 1.30 ms |
| always heavy | -0.100 | 0.180 | 0.577 | 3.50 ms |
| F direct (utility regression) | 0.382 ± 0.001 | 0.408 | 0.001 | 0.78 ms |
| **F learned (decomposed)** | **0.382 ± 0.001** | **0.408** | **0.001** | 0.79 ms |

Interpretation (validation only; the test evaluation is Day 05): the learned selector
improves utility over the best static policy by about 0.016 (4% relative) and
deadline-aware accuracy by about 2.8 points, while almost never missing a deadline.
The improvement is modest because (i) under many seen budgets only the light model fits,
and (ii) under heavy corruption all models are near chance, so escalation rarely helps.
