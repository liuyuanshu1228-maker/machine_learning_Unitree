# Methodology

This document fixes the experimental design **before** experiments are run. Any later
change is recorded in `docs/research_log.md` with its reason.

## 1. Overview

```text
 image ──► light model (probe) ──► cheap features ──► selector ──► {use light | run medium | run heavy}
            (always executed)       (image stats,        (MLP + expected
                                     confidence,          utility)
                                     entropy, budget)
```

The system must output a class prediction for each input before a deadline *D* (ms), on
a CPU with a thread budget *T*. Strategies differ in which perception model(s) they run.

## 2. Task and dataset

- **Dataset:** CIFAR-10 (Krizhevsky, 2009): 60,000 colour 32x32 images, 10 classes,
  50,000 train and 10,000 test.
- **Why:** it trains on a laptop CPU within the compute budget and is a standard benchmark.
- **Proxy status:** CIFAR-10 classification is **not** robotic navigation. It stands in for
  a perception module whose output feeds a decision. Results about *relative* behaviour
  (accuracy vs latency vs robustness vs selection) are the object of study, not absolute
  accuracy.
- **Robotics-relevant datasets considered for future work:** datasets with egocentric
  robot or driving imagery under varying illumination would be more realistic. They are
  out of scope here because of download size and CPU training cost.

## 3. Data acquisition

The archive `cifar-10-python.tar.gz` (MD5 `c58f30108f718f92721af3b95e74349a`, as published
on the dataset page) must be placed in `data/`. The loader verifies the checksum, extracts
the archive and caches the arrays as `data/cifar10.npz`. It never downloads automatically,
because the development environment cannot reach the dataset host.

## 4. Data partitions (leakage control)

All partitions are stratified by class and generated deterministically from
`partition_seed` (default 0). Indices are saved to `results/partitions.json`.

| Partition | Source | Size (quick/full) | Used for |
|---|---|---|---|
| `train` | CIFAR train | 40,000 | Fitting perception model weights |
| `val` | CIFAR train | 5,000 | Perception model selection (best epoch), learning-rate sanity |
| `sched_train` | CIFAR train | 4,000 | Training the selector (features + targets) |
| `sched_val` | CIFAR train | 1,000 | Selector hyperparameters, early stopping, rule/threshold tuning |
| `test` | CIFAR test | 10,000 | **Final evaluation only** |

Rules:

1. Perception models never see `sched_*` or `test`.
2. The selector and all tunable baselines (confidence threshold, rule thresholds) are fitted
   on `sched_train` and tuned on `sched_val` **only**.
3. `test` is used once per reported configuration. No hyperparameter is chosen on it.
4. Normalisation statistics are computed on `train` only.
5. A unit test checks that the partitions are pairwise disjoint and cover the intended
   sizes.

## 5. Perception models

| Tier | Architecture | Parameters (approx.) |
|---|---|---|
| light | 3-block CNN, base width 32 | 0.1 M |
| medium | CIFAR ResNet-18, base width 16 | 0.7 M |
| heavy | CIFAR ResNet-18, base width 32 | 2.8 M |

ResNet-50 and full-width ResNet-18 were measured to be infeasible to train from scratch on
the available CPU (Day 01 log). Pretrained ImageNet weights could not be downloaded, and
32x32 inputs would require resizing that changes latency.

**Training:** cross-entropy loss, SGD with Nesterov momentum 0.9, weight decay 5e-4,
one-cycle learning-rate schedule, batch size 128, augmentation = random crop (padding 4) +
horizontal flip. The checkpoint with the best `val` accuracy is kept. Training is resumable
from per-epoch checkpoints because the execution environment limits each command to about
3 minutes.

## 6. Environmental corruptions

Implemented in `src/corruptions/`, deterministic given a seed, applied to uint8 images,
5 severities each:

| Corruption | Mechanism | Robotic analogue |
|---|---|---|
| `gaussian_noise` | additive N(0, σ²) | sensor noise, high ISO |
| `motion_blur` | linear blur kernel of length k at a random angle | ego-motion |
| `low_light` | intensity scaling plus gamma, with shot-like noise | dusk, indoor darkness |
| `contrast` | blend towards the image mean | fog, glare, haze |
| `occlusion` | random grey rectangles covering a fraction of the image | partial blockage, dirt on lens |

**Seen / unseen split (for RQ4):**
- Seen during selector training: `gaussian_noise`, `motion_blur`, `low_light`, `contrast`
  at severities {1, 3, 5}, plus clean images.
- Unseen corruption type: `occlusion` (all severities).
- Unseen severities: {2, 4} of the seen types.

## 7. Computational budgets

Two independent budget dimensions:

1. **Thread budget T** (a real hardware constraint): `torch.set_num_threads(T)`, T ∈ {1, 2, 4}
   seen; T = 3 is held out as an unseen budget. Latency is **measured**, not simulated.
2. **Deadline D** (an imposed constraint): the time by which a prediction must be
   available. Deadline values are set on Day 03 from measured latency quantiles, so that
   they lie between the cost levels of the models. They are recorded in
   `configs/base.yaml` once measured.

**Latency model.** For each (model, T) pair, batch-1 latency is measured N times
(after warm-up) on real images. Because a CNN's runtime does not depend on its input,
system-level evaluation assigns each test sample a latency drawn (seeded) from that
empirical distribution, plus measured overheads (feature extraction, selector inference).
This assumption is checked on Day 05 by timing the real end-to-end pipeline on a subset and
comparing it with the simulated distribution.

## 8. Adaptive selector

- **Inputs (all available at runtime without ground truth or unexecuted models):** mean
  brightness, RMS contrast, log Laplacian variance (sharpness), light-model max softmax
  probability, predictive entropy and top-1/top-2 margin, deadline D, thread budget T, and
  the measured latency of the light probe.
- **Output:** for each model m, an estimate p̂_m = P(model m is correct | features).
- **Training target:** measured correctness of each model on `sched_train` samples under
  seen conditions. Loss: binary cross-entropy summed over the three heads.
  BCE is a proper scoring rule, so minimising it targets calibrated probabilities, which
  the expected-utility step needs.
- **Decision rule:**

  E[U_m] = p̂_m · P(L_m ≤ D) − λ · E[L_m] / D − μ · P(L_m > D)

  where L_m is the end-to-end latency if model m's answer is used (the light probe and
  overheads are always paid). P(·) and E[·] come from the empirical latency distribution for
  the current T. The selector picks argmax_m E[U_m].
- **Realised utility** of a decision on sample i:
  U_i = 1[correct_i ∧ L_i ≤ D] − λ · L_i / D − μ · 1[L_i > D].
  Defaults λ = 0.1, μ = 0.2. λ penalises compute use (energy proxy); μ penalises missed
  deadlines beyond the lost correctness. Their influence is ablated on Day 06.
- An alternative selector that regresses utilities directly (MSE) is compared on Day 04.

## 9. Strategies compared (Day 05)

| ID | Strategy | Deployable |
|---|---|---|
| A | Always light | yes |
| B | Always medium | yes |
| C | Always heavy | yes |
| D | Confidence cascade: run light; if max-prob < τ, escalate to the most accurate model expected to fit the deadline | yes |
| E | Hand-designed rules on brightness, sharpness and deadline | yes |
| F | Learned MLP selector (expected utility) | yes |
| G | Oracle: cheapest model that is correct and on time (uses ground truth) | **no** (upper bound) |

τ and the rule thresholds are tuned on `sched_val`.

## 10. Metrics

- **Model level:** accuracy, macro precision/recall/F1, cross-entropy (train/val loss),
  confusion matrix, parameter count, serialized model size, median and P95 batch-1
  latency per thread budget, ECE (15 equal-width bins), mean confidence, predictive
  entropy.
- **System level:** deadline-aware accuracy (fraction correct **and** on time), deadline
  violation rate, mean end-to-end latency, mean realised utility, model selection
  frequency, all reported per corruption condition and budget.
- **Simulation (if implemented):** success rate, collision rate, path length, steps to
  completion, decision latency.

## 11. Statistics and seeds

- `partition_seed = 0` for data splits; `train_seed` for perception models
  (quick mode: one seed per model, so perception results are **single-seed / preliminary**).
- Selector training and system evaluation: 5 seeds (selector initialisation and latency
  sampling). Report mean ± standard deviation and 95% t-intervals over seeds.
- Paired comparisons between strategies use per-sample utilities with a paired bootstrap
  (1,000 resamples) for the confidence interval of the difference.
- `torch.use_deterministic_algorithms` is not enabled (CPU training here is deterministic
  in practice for these layers), but every random source (Python, NumPy, PyTorch, corruption
  RNG, latency sampling) is seeded via `src/utils/seed.py`. Latency measurements are
  inherently non-deterministic; that variation is part of what is measured.

## 12. Execution modes

| Mode | Purpose | Data | Training |
|---|---|---|---|
| `smoke` | Check that the whole pipeline runs | 1,000 train / 500 test samples | 1 epoch |
| `quick` | Genuine preliminary results | Full partitions | light 15, medium 12, heavy 10 epochs |
| `full` | More thorough study | Full partitions | longer schedules, 3 perception seeds |

Every result file records the mode that produced it. Reported numbers state their mode.
