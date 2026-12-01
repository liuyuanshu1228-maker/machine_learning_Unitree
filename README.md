# Beyond Model Accuracy

**Investigating the reliability of resource-constrained autonomous perception.**

> *Does a more accurate perception model make a robot more reliable when every prediction
> has to arrive before a control deadline on limited hardware? And can a small learned
> selector that picks a model per input do better than any fixed choice?*

This is an independent, undergraduate-level experimental research project. It trains
perception models of increasing cost, measures their real CPU latency and their
robustness to environmental corruption, and compares seven model-selection strategies by
**deadline-aware system utility** instead of standalone accuracy. A simple closed-loop
navigation simulation checks whether the differences carry over to a downstream task.

> **Scope and status.** Not published research and no novelty claim: the adaptive-inference
> ideas used here are established in the literature ([LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)).
> All results come from the **quick** execution mode with a **single training seed** per
> perception model, so they are **preliminary**. CIFAR-10 is a **proxy** perception task.
> No physical robot was used; the simulation is a simplified symbolic grid world.

---

## Contents

1. [Key findings](#1-key-findings)
2. [Motivation and research questions](#2-motivation-and-research-questions)
3. [System overview](#3-system-overview)
4. [Experimental design](#4-experimental-design)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [Reproducing the results](#7-reproducing-the-results)
8. [Repository structure](#8-repository-structure)
9. [Documentation map](#9-documentation-map)
10. [Development process](#10-development-process)
11. [References](#11-references)

---

## 1. Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **The most accurate model was the worst fixed choice.** The heavy model (0.879 clean accuracy) missed 57.7% of deadlines across the tested budgets: utility −0.102, against 0.363 for the light model (0.798 accuracy). | §5.2, §5.4 |
| 2 | **The environment changes which model is best and how much its confidence can be trusted.** Under noise, blur and low light the light model was the most accurate; the larger models became the most over-confident (mean corrupted ECE 0.33–0.34 vs 0.22). | §5.3 |
| 3 | **The learned selector was the best deployable strategy, but only by a small margin.** Utility 0.373 vs 0.370 for tuned rules (+0.003, 95% CI [0.002, 0.004]); a hindsight oracle reaches 0.460, so the gap to what is possible (0.087) is much larger than the gain. | §5.4 |
| 4 | **It generalised to unseen budgets and severities but failed under an unseen corruption type.** Under occlusion it scored 0.017 below always-light, because its correctness estimates became miscalibrated (ECE 0.004 → 0.14–0.15). | §5.6 |
| 5 | **Adaptivity has a cost.** The selector's own decision path takes ≈0.25 ms, about as long as the light model. At tight deadlines (where nothing else fits) and when compute is expensive, it loses to the static policy. | §5.7, §5.8 |
| 6 | **Simulated latency must be validated.** Comparing against real end-to-end timing showed that the first overhead estimate was incomplete. Correcting it removed more than half of the selector's apparent advantage. | §5.4 |
| 7 | **The utility you optimise must match the task.** In the navigation simulation, always-medium beat the utility-optimal selector at 1 thread / 2 ms, because waiting costs little in that task but the utility penalised lateness. | §5.5 |

Hypotheses ([RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md)): H1, H2, H3 supported; H4 weakly
supported (statistically clear, practically small); H5 supported for an unseen corruption
type, not for unseen budgets.

---

## 2. Motivation and research questions

Model leaderboards report accuracy. A robot, however, consumes predictions inside a control
loop with a fixed period, on a CPU shared with other processes, under lighting, motion and
sensor conditions that differ from the training data. A correct answer that arrives after
the control tick it was needed for is useless. This project measures the gap between
**model-level** and **system-level** performance under controlled conditions.

| ID | Research question |
|---|---|
| RQ1 | Does higher standalone model accuracy necessarily lead to better autonomous-system performance? |
| RQ2 | How do inference latency, environmental uncertainty and computational constraints influence the effectiveness of models? |
| RQ3 | Can a learning-based adaptive model selector achieve better accuracy–efficiency trade-offs than static model selection? |
| RQ4 | Can adaptive model selection generalise to unseen environmental conditions and computational budgets? |
| RQ5 | Under what conditions does adaptive machine learning fail to improve system-level reliability? |
| RQ6 | How can the gap between model-level intelligence and system-level autonomy be investigated through reproducible experiments? |

Each hypothesis H1–H5 is stated with an explicit falsification criterion in
[RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md).

---

## 3. System overview

```text
                        ┌──────────── always executed ─────────────┐
 camera image ──► light model (probe) ──► runtime features ──► selector ──► decision
                     │                    • brightness           (MLP +      ├─ use light answer
                     │                    • RMS contrast          expected   ├─ run medium model
                     │                    • sharpness             utility)   └─ run heavy model
                     │                    • probe confidence,
                     │                      entropy, margin
                     │                    • deadline D, threads T
                     └──── prediction reused if "light" is chosen

 utility of the answer:  U = 1[correct AND latency ≤ D] − λ·latency/D − μ·1[latency > D]
                         (λ = 0.1 compute cost, μ = 0.2 deadline-miss penalty)
```

The selector does **not** learn latency. A small MLP learns only *P(model k is correct |
features)* from data; latency comes from **measured** distributions for each thread
budget. The decision maximises

```text
E[U_k] = p_k · P(L_k ≤ D) − λ · E[L_k] / D − μ · P(L_k > D)
```

where L_k is the end-to-end latency of choice k: the probe, plus the measured decision
overhead, plus model k if it is not the light model. Because budgets enter only through
measurements, the selector handles unseen deadlines exactly rather than by extrapolation.
Full derivation and loss justification: [docs/utility_function.md](docs/utility_function.md).

---

## 4. Experimental design

### 4.1 Data and leakage control

CIFAR-10 (32×32, 10 classes) is used as a fast, standard proxy for a perception module.
All partitions are stratified, disjoint and generated from a fixed seed:

| Partition | Source | Size | Used for |
|---|---|---|---|
| `train` | CIFAR train | 40,000 | fitting perception-model weights |
| `val` | CIFAR train | 5,000 | choosing the best epoch |
| `sched_train` | CIFAR train | 4,000 | training the selector |
| `sched_val` | CIFAR train | 1,000 | selector early stopping; tuning τ and rule thresholds |
| `test` | CIFAR test | 10,000 | **final evaluation only** |

Perception models never see `sched_*` or `test`; the selector and every tuned baseline
never see `test`. Normalisation statistics come from `train` only. These rules are
checked by tests (`tests/test_leakage.py`).

### 4.2 Perception models

| Tier | Architecture | Parameters | Size | Epochs | Clean test acc. | ECE |
|---|---|---|---|---|---|---|
| light | 3-block CNN, width 32 | 94,762 | 0.39 MB | 15 | 0.7981 | 0.018 |
| medium | CIFAR ResNet-18, width 16 | 701,466 | 2.85 MB | 12 | 0.8661 | 0.022 |
| heavy | CIFAR ResNet-18, width 32 | 2,797,610 | 11.25 MB | 10 | 0.8792 | 0.025 |

Trained from scratch on CPU: SGD with Nesterov momentum, one-cycle learning rate, random
crop + flip, best-validation checkpoint. Full-width ResNet-18 (≈9.5 min/epoch) and
ResNet-50 (≈33 min/epoch) were measured to be infeasible on the available CPU. Pretrained
weights could not be downloaded.

### 4.3 Environmental corruptions

| Corruption | Mechanism | Robotic analogue |
|---|---|---|
| Gaussian noise | additive noise | sensor noise |
| Motion blur | line kernel at a random angle | ego-motion |
| Low light | darkening + gamma + signal-dependent noise | dusk, indoor darkness |
| Contrast | blend towards the image mean | fog, glare |
| Occlusion | grey rectangle covering 10–50% of the image | blocked or dirty lens |

Five severities each. **Seen** by the selector: the first four types at severities
{1, 3, 5}. **Held out:** occlusion (an unseen type) and severities {2, 4}.

### 4.4 Computational budgets

- **Thread budget T** (a real hardware constraint): PyTorch limited to 1, 2 or 4 CPU
  threads; T = 3 is held out. Batch-1 latency is measured 300 times per (model, T).
- **Deadline D** (an imposed constraint): {1, 2, 4, 8} ms, chosen from the measured
  latencies before any selector was trained; {1.5, 3, 6, 12} ms are held out.

### 4.5 Strategies compared

| ID | Strategy | How it decides | Deployable |
|---|---|---|---|
| A | Always light | fixed | ✓ |
| B | Always medium | fixed | ✓ |
| C | Always heavy | fixed | ✓ |
| D | Confidence cascade | run light; if max-probability < τ (= 0.52), escalate to the most accurate model expected to meet the deadline | ✓ |
| E | Tuned rules | dark or noisy-looking images → light, otherwise medium if it fits (thresholds tuned on `sched_val`) | ✓ |
| F | **Learned selector** | MLP correctness estimates + measured latency → maximum expected utility | ✓ |
| G | Oracle | hindsight: knows correctness and realised latency | ✗ (upper bound) |

### 4.6 Statistics

Five selector seeds and five independent latency-draw streams; all strategies see the same
images and latency draws (common random numbers); 95% confidence intervals for strategy
differences come from an image-level paired bootstrap (1,000 resamples).

---

## 5. Results

All numbers below are copied from [`report/tables_quick.md`](report/tables_quick.md),
which `scripts/make_report_tables.py` generates from `results/quick/`.

### 5.1 Accuracy versus cost

<p align="center"><img src="figures/quick/day02/complexity_latency_vs_accuracy.png" width="640"></p>

### 5.2 Measured latency (batch 1, ms)

| Threads | light median / P95 | medium median / P95 | heavy median / P95 |
|---|---|---|---|
| 1 | 0.37 / 0.45 | 1.59 / 2.07 | 4.96 / 5.83 |
| 2 | 0.25 / 0.39 | 1.17 / 1.70 | 3.11 / 3.71 |
| 3 | 0.23 / 0.37 | 1.05 / 1.38 | 2.47 / 3.27 |
| 4 | 0.21 / 0.31 | 0.96 / 1.21 | 2.15 / 2.63 |

For a fixed model, deadline-aware accuracy is accuracy × P(latency ≤ D): a step function
of the deadline. At 1 thread with D = 4 ms the heavy model delivers almost nothing on time,
while the medium model delivers about 0.87 on clean data.

<p align="center"><img src="figures/quick/day03/deadline_aware_accuracy_static.png" width="720"></p>

### 5.3 Robustness to environmental corruption

| Test accuracy (mean over severities) | light | medium | heavy |
|---|---|---|---|
| clean | 0.798 | 0.866 | 0.879 |
| contrast | 0.399 | 0.546 | 0.587 |
| Gaussian noise | 0.338 | 0.323 | 0.340 |
| low light | 0.163 | 0.157 | 0.159 |
| motion blur | 0.412 | 0.386 | 0.380 |
| occlusion | 0.530 | 0.540 | 0.563 |
| **mean over 25 corrupted conditions** | 0.368 | 0.390 | 0.406 |
| **mean corrupted ECE** | 0.217 | 0.344 | 0.325 |

<p align="center"><img src="figures/quick/day03/accuracy_vs_severity.png" width="900"></p>

The ranking of models changes with the environment. The larger models keep their
confidence while accuracy collapses, which makes confidence-based escalation least
reliable exactly when inputs are degraded.

### 5.4 System-level comparison (test, seen conditions × seen budgets, 5 seeds)

| Strategy | Utility | Deadline-aware acc. | Deadline violations | Mean latency |
|---|---|---|---|---|
| A always light | 0.3633 | 0.3770 | 0.0% | 0.29 ms |
| B always medium | 0.2228 | 0.3241 | 20.1% | 1.30 ms |
| C always heavy | −0.1017 | 0.1778 | 57.7% | 3.50 ms |
| D confidence cascade | 0.3591 | 0.3965 | 0.1% | 1.18 ms |
| E tuned rules | 0.3698 | 0.3974 | 0.1% | 0.75 ms |
| **F learned selector** | **0.3728** | **0.4061** | 0.2% | 0.94 ms |
| G oracle (not deployable) | 0.4597 | 0.4769 | 0.0% | 0.42 ms |

Paired differences in utility (95% CI): F − E = +0.0030 [0.0020, 0.0040];
F − A = +0.0096 [0.0085, 0.0106]; F − D = +0.0137 [0.0128, 0.0146].

<p align="center"><img src="figures/quick/day05/strategy_comparison.png" width="820"></p>
<p align="center"><img src="figures/quick/day05/deadline_aware_accuracy_by_budget.png" width="820"></p>

**Latency-model validation.** The first evaluation used a 0.09 ms decision overhead
(features + MLP only), under which the selector appeared to score 0.381. Timing the real
end-to-end pipeline showed the per-sample latency-model lookup was missing. With the
measured full decision path (0.23–0.26 ms), real and simulated deadline-violation rates
agree within about one percentage point. Real median latency is still 0.1–0.3 ms higher
than simulated, so the simulation remains slightly optimistic. Both runs are kept in
`results/quick/system/`.

### 5.5 Closed-loop navigation simulation

A 10 × 10 grid with hazard cells and four environmental zones. Before entering a cell the
robot uses a **real stored test prediction** of the chosen model (animal classes =
hazard, vehicle classes = free). A late answer means the robot holds position for one
tick; a missed hazard is a collision; false alarms block cells. 3 seeds × 100 episodes ×
9 budgets per strategy ([docs/simulation_methodology.md](docs/simulation_methodology.md)).

| Strategy | Success | Collision | Stuck | Timeout |
|---|---|---|---|---|
| A always light | 0.179 | 0.173 | 0.648 | 0.000 |
| B always medium | 0.257 | 0.119 | 0.625 | 0.000 |
| C always heavy | 0.153 | 0.069 | 0.376 | 0.402 |
| D confidence cascade | 0.239 | 0.135 | 0.626 | 0.000 |
| E tuned rules | 0.243 | 0.128 | 0.629 | 0.000 |
| **F learned selector** | **0.267** | 0.132 | 0.601 | 0.000 |
| G oracle | 0.414 | 0.063 | 0.523 | 0.000 |

<p align="center"><img src="figures/quick/day05/simulation_success_by_budget.png" width="820"></p>

The task is harsh: most failures are "stuck", caused by false hazard detections that
block every path. At 1 thread and a 2 ms control period, always-medium (≈0.25) beats the
learned selector (≈0.17). The selector avoids medium there because it is sometimes late,
but in this task being late only costs a waiting tick.

### 5.6 Generalisation (no retraining or retuning)

| Scenario | Learned − best non-learned | Learned − best static | Gap to oracle |
|---|---|---|---|
| in distribution | +0.0030 | +0.0095 | 0.087 |
| unseen severities {2, 4} | +0.0028 | +0.0104 | 0.092 |
| **unseen corruption type (occlusion)** | **−0.0173** | **−0.0173** | 0.127 |
| unseen thread budget (T = 3) | +0.0042 | +0.0106 | 0.090 |
| unseen deadlines {1.5, 3, 6, 12} ms | +0.0084 | +0.0205 | 0.095 |
| unseen threads and deadlines | +0.0120 | +0.0207 | 0.107 |

Under occlusion the selector's correctness estimates for the medium and heavy models
degrade (AUROC 0.837 → about 0.70, ECE 0.004–0.006 → 0.14–0.15): it escalates when it
should not.

<p align="center"><img src="figures/quick/day06/generalisation_utility.png" width="900"></p>

### 5.7 Ablations and sensitivity

| Variant (test, seen settings) | Utility |
|---|---|
| full learned selector | 0.3728 |
| without image-statistics features | 0.3628 |
| without probe-confidence features | 0.3690 |
| without thread-budget awareness | 0.3698 |
| without latency penalties in decisions | 0.3680 |
| logistic regression instead of MLP | 0.3637 |
| trained on 10% of images (400) | 0.3708 |
| no adaptive selection (always light) | 0.3633 |

- Image statistics are the most important features. Without them the selector is no
  better than always-light.
- The relationship between features and correctness is non-linear: logistic regression
  gives no benefit over static.
- The selector needs little data: 400 training images give most of the gain.
- With λ = 0.3 (compute expensive) the selector scores 0.313 against 0.336 for
  always-light: its fixed decision overhead outweighs its better choices.

<p align="center"><img src="figures/quick/day06/ablations_datasize_tau.png" width="900"></p>

### 5.8 Failure analysis and trade-offs

- **Confident errors:** under low light, 35% (medium) and 27% (heavy) of errors have
  confidence ≥ 0.9, against 3% for the light model.
- **Selector decisions:** 23.8% escalate. 8.1% of all decisions are unnecessary escalations
  (light was already correct); 3.0% are missed escalations; 0.2% miss the deadline.
- **Static beats learned in 9 of 23 analysed slices:** all budgets with D = 1 ms, D = 2 ms
  at 1–2 threads, the noise / low-light / motion-blur conditions, and occlusion.
- **Pareto frontier:** the non-dominated deployable strategies are always-light, the
  learned selector at different λ values, and (almost) the tuned rules. The confidence
  cascade is dominated at every threshold.

<p align="center"><img src="figures/quick/day06/pareto_frontier.png" width="560"></p>

---

## 6. Limitations

- **Proxy task.** 32×32 classification is not robotic perception (no detection, depth,
  temporal context or high-resolution input).
- **Preliminary training.** Single seed; the heavy model was trained for only 10 epochs, so
  the 1.3-point heavy-vs-medium accuracy gap partly reflects the training budget.
- **One CPU in a virtual machine.** Latency drifts between runs (heavy at 4 threads: 2.83 ms
  in one run, 2.15 ms in another). Thread limits are a narrow model of resource contention.
- **Corruption design.** Low light was too severe at every severity. It was deliberately
  not retuned after seeing test results.
- **Latency resampling.** System evaluation draws per-sample latencies from measured
  distributions; this was validated against real timing but remains slightly optimistic.
- **Symbolic simulation.** The class-to-hazard mapping is arbitrary; nothing was tuned on
  the simulation; no physical robot was used.
- **Full mode not executed.** `configs/full.yaml` (longer training, 3 perception seeds) is
  defined but was never run.

Future work is listed in [report/REPORT.md §11](report/REPORT.md#11-future-work).

---

## 7. Reproducing the results

### 7.1 Setup

```bash
git clone https://github.com/liuyuanshu1228-maker/machine_learning_Unitree.git
cd machine_learning_Unitree
python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest                      # 90 tests, CPU only, no dataset needed
```

### 7.2 Data

Download [`cifar-10-python.tar.gz`](https://www.cs.toronto.edu/~kriz/cifar.html) and place
it, unextracted, in `data/`. The loader checks the MD5 (`c58f30108f718f92721af3b95e74349a`)
and never downloads anything itself.

### 7.3 Pipeline

Several scripts stop cleanly before a time limit and resume on the next call (the
development environment limited each command to about 3 minutes). Re-run a script until
it reports `done`.

```bash
python scripts/prepare_data.py --mode quick                 # partitions, train-only statistics
python scripts/train.py --mode quick --tier light           # repeat until done; then medium, heavy
python scripts/evaluate_models.py --mode quick              # clean test metrics (Day 02)
python scripts/benchmark_latency.py --mode quick            # latency at 1-4 threads (Day 03)
python scripts/evaluate_conditions.py --mode quick          # per-sample predictions, 26 conditions
python scripts/analyze_robustness.py --mode quick
python scripts/train_selector.py --mode quick               # selector (Day 04)
python scripts/evaluate_system.py --mode quick --stage tune
python scripts/evaluate_system.py --mode quick --stage overheads
python scripts/evaluate_system.py --mode quick --stage tune  # re-tune with full-path overhead
python scripts/evaluate_system.py --mode quick --stage evaluate
python scripts/evaluate_system.py --mode quick --stage validate
python scripts/evaluate_system.py --mode quick --stage report
python scripts/run_simulation.py --mode quick               # closed-loop simulation (Day 05)
python scripts/analyze_generalisation.py --mode quick       # Day 06
python scripts/analyze_ablations.py --mode quick
python scripts/analyze_failures.py --mode quick
python scripts/make_report_tables.py --mode quick           # regenerate report/tables_quick.md
```

Seeds, artefact sizes, execution modes and known weaknesses are documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). On different hardware, re-derive the
deadlines from your own `latency_summary.csv` first: absolute latencies will differ.

### 7.4 Execution modes

| Mode | Purpose | Executed here |
|---|---|---|
| `smoke` | check the pipeline end-to-end on 1,000 images, 1 epoch | Day 01–02 scripts only |
| `quick` | genuine preliminary results | **all reported results** |
| `full` | longer training, 3 perception seeds, more latency samples | not executed |

### 7.5 Recorded environment

Linux VM (Ubuntu 22.04) on a laptop with an Intel Core i7-13650HX, 4 logical CPUs exposed,
5.85 GB RAM, **no GPU**; Python 3.10.12, PyTorch 2.9.1 (CPU build). See
`results/environment.json`.

---

## 8. Repository structure

```text
├── configs/                 base.yaml + smoke / quick / full overrides (validated on load)
├── src/
│   ├── data/                CIFAR-10 loading (MD5-checked), partitions, augmentation
│   ├── models/              SmallCNN, CIFAR ResNet-18 (configurable width), size/params
│   ├── training/            resumable training (exact chunked resumption), prediction
│   ├── corruptions/         five deterministic corruptions × five severities
│   ├── benchmarking/        batch-1 latency under thread budgets, empirical distributions
│   ├── scheduler/           runtime features, records, utility, latency model, MLP selector
│   ├── baselines/           static, confidence cascade, rules, oracle
│   ├── simulation/          closed-loop grid-world navigation
│   ├── evaluation/          metrics (accuracy, ECE, entropy), system evaluation, strategy runner
│   ├── analysis/            plotting style, shared Day 06 experiment helpers
│   ├── utils/               config loader, seeding, shared loaders
│   └── pipeline.py          glue: budgets, latency models, overhead measurement
├── scripts/                 one entry point per experiment (see §7.3)
├── tests/                   90 tests: data, leakage, corruptions, models, training,
│                            latency, utility, selector, baselines, simulation, results
├── results/quick/           CSV / JSON outputs of every experiment (small, tracked)
├── figures/quick/day0X/     figures grouped by milestone
├── report/                  REPORT.md and generated tables_quick.md
├── docs/                    research log, milestones, utility, simulation, reproducibility
└── .github/workflows/       CI: CPU-only test suite on every push
```

Not tracked in Git: `data/` (dataset) and `artifacts/` (checkpoints, logits, latency
samples, selector weights; ≈94 MB), regenerated by the pipeline.

---

## 9. Documentation map

| Document | What it contains |
|---|---|
| [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) | motivation, RQ1–RQ6, hypotheses H1–H5 with falsification criteria |
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | adaptive inference, calibration, selective prediction, robustness; verified references |
| [METHODOLOGY.md](METHODOLOGY.md) | experimental design fixed before the experiments |
| [report/REPORT.md](report/REPORT.md) | full research report: abstract → future work |
| [report/tables_quick.md](report/tables_quick.md) | every result table, generated from `results/quick/` |
| [LEARNING_GUIDE.md](LEARNING_GUIDE.md) | all ML concepts used (with maths, code pointers, discussion questions) |
| [docs/utility_function.md](docs/utility_function.md) | utility, expected-utility decision rule, why BCE |
| [docs/simulation_methodology.md](docs/simulation_methodology.md) | simulation mechanism, protocol and caveats |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | setup, ordered commands, seeds, artefacts, known weaknesses |
| [docs/research_log.md](docs/research_log.md) | what was actually done, including mistakes and corrections |
| [docs/milestones.md](docs/milestones.md) | Day 01–07 tracker and completion checklists |

---

## 10. Development process

The project was developed in seven sequential milestones (stages, not calendar days),
each ending in tested, committed work:

| Milestone | Focus |
|---|---|
| Day 01 | research questions, literature review, methodology, environment |
| Day 02 | data pipeline, models, resumable training, baselines |
| Day 03 | corruptions, latency benchmarking, robustness analysis |
| Day 04 | runtime features, utility function, MLP selector |
| Day 05 | baselines, system-level evaluation, latency validation, simulation |
| Day 06 | generalisation, ablations, failure analysis, Pareto frontier |
| Day 07 | tests and CI, learning guide, report, reproducibility, claims review |

Git timestamps are the real ones; all milestones were completed on 2026-12-16 (UTC).
Mistakes found along the way (an incomplete overhead measurement, a strawman rule
baseline, a commit made with a failing test, an overstated claim) are recorded with their
corrections in the [research log](docs/research_log.md). AI-assisted development is
disclosed in [report/REPORT.md §12](report/REPORT.md#12-ai-assisted-development).

---

## 11. References

Main sources (full list with verification notes in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)):

- Teerapittayanon, McDanel & Kung (2016). *BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks.* ICPR.
- Huang et al. (2018). *Multi-Scale Dense Networks for Resource Efficient Image Classification.* ICLR.
- Bolukbasi, Wang, Dekel & Saligrama (2017). *Adaptive Neural Networks for Efficient Inference.* ICML.
- Guo, Pleiss, Sun & Weinberger (2017). *On Calibration of Modern Neural Networks.* ICML.
- Hendrycks & Gimpel (2017). *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks.* ICLR.
- Geifman & El-Yaniv (2017). *Selective Classification for Deep Neural Networks.* NeurIPS.
- Hendrycks & Dietterich (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR.
- Ovadia et al. (2019). *Can You Trust Your Model's Uncertainty?* NeurIPS.
- He, Zhang, Ren & Sun (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Krizhevsky (2009). *Learning Multiple Layers of Features from Tiny Images.* Tech. report (CIFAR-10).

## Licence

MIT. See [LICENSE](LICENSE).
