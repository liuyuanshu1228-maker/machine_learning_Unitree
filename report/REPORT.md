# Beyond Model Accuracy: Investigating the Reliability of Resource-Constrained Autonomous Perception

*Independent undergraduate research project. Not peer-reviewed. No novelty is claimed:
the methods are small-scale versions of established adaptive-inference ideas. All numbers
come from `report/tables_quick.md`, which is generated from `results/quick/` by
`scripts/make_report_tables.py`. All results are from the **quick** execution mode:
perception models were trained with a single seed, so they are **preliminary**.*

## Abstract

Higher standalone accuracy does not guarantee better behaviour of a system that must act
on predictions before a deadline with limited compute. We trained three CIFAR-10
classifiers of increasing cost on a laptop CPU (clean test accuracy 0.798 / 0.866 / 0.879;
median batch-1 latency 0.37 / 1.60 / 4.96 ms at one thread). We benchmarked them under five
synthetic corruptions and four CPU thread budgets, and compared seven model-selection
strategies by a deadline-aware utility. The most accurate model was the *worst* static
choice under the tested budgets (utility −0.102 vs 0.363 for the cheapest model), because
it missed 58% of deadlines. A small MLP selector, which estimates each model's probability
of being correct from cheap runtime features and maximises expected utility, was the best
deployable strategy on in-distribution test data (0.373). Its margin over a tuned
hand-written rule was small (+0.003, 95% CI [0.002, 0.004]), far below the 0.087 gap to a
hindsight oracle. It generalised to unseen thread budgets, deadlines and corruption
severities, but **lost to the static policy under an unseen corruption type** (occlusion,
−0.017), where its probability estimates became miscalibrated. It also lost whenever
deadlines left no room to escalate, because its own decision overhead (≈0.25 ms, found
only by validating the simulation against real timings) was then pure cost. In a symbolic
closed-loop navigation simulation the selector had the highest success rate among
deployable strategies (0.267), but a static medium model was close (0.257) and better at
one budget. This exposes a mismatch between the utility function and the task's real cost
of waiting.

## 1. Introduction

Robots run perception inside control loops with fixed periods, on hardware shared with
other processes, in conditions that differ from curated datasets. A prediction that
arrives late is useless for the control tick it was meant for. This project asks whether
choosing a perception model *per input and per compute budget* improves system-level
reliability, and when it does not.

## 2. Research motivation

See `RESEARCH_PROPOSAL.md`. In short: model-level metrics (accuracy, calibration) and
system-level outcomes (on-time correct decisions, task success) can disagree, and the
disagreement depends on latency, environmental conditions and compute budgets.

## 3. Related work

See `LITERATURE_REVIEW.md` for the full review with verified references. Closest prior
work: learned network selection for efficient inference (Bolukbasi et al., 2017),
early-exit networks (Teerapittayanon et al., 2016; Huang et al., 2018; Kaya et al., 2019),
calibration (Guo et al., 2017), confidence baselines (Hendrycks & Gimpel, 2017),
selective classification (Geifman & El-Yaniv, 2017), corruption robustness (Hendrycks &
Dietterich, 2019) and uncertainty under shift (Ovadia et al., 2019). The emphasis here is
on explicit deadlines, *measured* CPU latency under thread budgets, and testing
generalisation of the selector to unseen conditions and budgets.

## 4. Research questions

RQ1–RQ6 and hypotheses H1–H5 with falsification criteria are listed in
`RESEARCH_PROPOSAL.md` §2–3 and answered in §9.

## 5. Methodology

Full design: `METHODOLOGY.md`; utility derivation: `docs/utility_function.md`;
simulation: `docs/simulation_methodology.md`.

- **Data.** CIFAR-10 as a proxy perception task (not robotic navigation). Stratified,
  disjoint partitions: train 40,000, val 5,000, sched_train 4,000, sched_val 1,000 (from
  the CIFAR training set); test 10,000 (CIFAR test set). Perception models never see
  sched/test data. The selector and every tuned baseline use only sched data. Test data
  is used only for final evaluation.
- **Models.** Light: 3-block CNN (95k parameters). Medium: CIFAR ResNet-18, width 16
  (0.70M). Heavy: ResNet-18, width 32 (2.8M). ResNet-50 and full-width ResNet-18 were
  measured to be infeasible to train on the CPU (Day 01 log).
- **Corruptions.** Gaussian noise, motion blur, low light, contrast, occlusion, at
  severities 1–5. Selector training used the first four at severities {1,3,5}; occlusion
  and severities {2,4} were held out.
- **Budgets.** Thread budget T ∈ {1,2,4} (T = 3 held out) is a real hardware constraint
  with measured latency. Deadlines D ∈ {1,2,4,8} ms (held out: {1.5,3,6,12}) were chosen
  from the measured latencies before any selector training.
- **Utility.** U = 1[correct ∧ L ≤ D] − 0.1·L/D − 0.2·1[L > D].
- **Selector (F).** The light model always runs as a probe. An MLP [128,128,128] maps 6
  runtime features (brightness, RMS contrast, log Laplacian variance, probe max
  probability, entropy, margin) to P(correct) for each model, trained with BCE. The
  decision maximises expected utility using measured latency distributions and the
  measured decision overhead.
- **Strategies.** A/B/C always light/medium/heavy; D confidence cascade (τ = 0.52); E
  tuned rules on image statistics; F learned; G hindsight oracle (not deployable).
- **Statistics.** 5 selector seeds × latency-draw streams, common random numbers across
  strategies, image-level paired bootstrap (1,000 resamples) for differences.

## 6. Experimental setup

| Item | Value |
|---|---|
| Hardware | Linux VM on the project owner's laptop: 4 logical CPUs (host Intel Core i7-13650HX), 5.85 GB RAM, no GPU |
| Software | Python 3.10.12, PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu (full list: `requirements.txt`, `results/environment.json`) |
| Training | SGD + Nesterov 0.9, wd 5e-4, one-cycle LR (max 0.1), batch 128, crop + flip; 15/12/10 epochs (light/medium/heavy); single seed (0) |
| Selector | Adam (lr 1e-3, wd 1e-4), batch 256, ≤ 60 epochs, early stopping (patience 10) on sched_val; dropout 0.1 |
| Seeds | partition 0; perception 0; selector {0,…,4}; corruption base 1234 (+1000 per partition) |
| Commands | `docs/REPRODUCIBILITY.md` |

## 7. Results

### 7.1 Model level (tables T1–T3)

Clean test accuracy: light 0.7981, medium 0.8661, heavy 0.8792; ECE 0.018 / 0.022 / 0.025.
Median latency at 1 thread: 0.37 / 1.59 / 4.96 ms; at 4 threads: 0.21 / 0.96 / 2.15 ms.
Averaged over the 25 corrupted conditions, accuracy falls to 0.368 / 0.390 / 0.406, and
ECE rises to 0.217 / 0.344 / 0.325. Model rankings change with the condition. Under
Gaussian noise (severity ≥ 3), motion blur (≥ 2) and low light (≥ 2) the light model is
the most accurate. Under contrast reduction the larger models keep a large lead
(severity-averaged 0.587 vs 0.399).

### 7.2 Deadline-aware performance of static models (Fig. `day03/deadline_aware_accuracy_static.png`)

Deadline-aware accuracy of a fixed model is acc × F_L(D). Over the seen budgets (T5),
always-heavy reaches deadline-aware accuracy 0.178 with a 57.7% violation rate, and
always-medium 0.324 with 20.1% violations, against always-light 0.377 with none.

### 7.3 Selector training (T4)

Logistic regression reaches validation BCE 0.571 (AUROC 0.73–0.77). MLPs reach
0.481–0.496 (AUROC 0.82–0.84) with ECE ≤ 0.022. The chosen MLP [128,128,128] is well
calibrated in distribution (`day04/selector_calibration.png`).

### 7.4 System level, in distribution (T5)

| Strategy | Utility | Deadline-aware acc | Violation | Mean latency (ms) |
|---|---|---|---|---|
| A always light | 0.3633 | 0.3770 | 0.0000 | 0.29 |
| B always medium | 0.2228 | 0.3241 | 0.2008 | 1.30 |
| C always heavy | −0.1017 | 0.1778 | 0.5772 | 3.50 |
| D confidence cascade | 0.3591 | 0.3965 | 0.0011 | 1.18 |
| E tuned rules | 0.3698 | 0.3974 | 0.0014 | 0.75 |
| **F learned selector** | **0.3728** | **0.4061** | 0.0017 | 0.94 |
| G oracle (not deployable) | 0.4597 | 0.4769 | 0.0000 | 0.42 |

Paired differences (image-level bootstrap, 95% CI): F − E = +0.0030 [0.0020, 0.0040];
F − A = +0.0096 [0.0085, 0.0106]; F − D = +0.0137 [0.0128, 0.0146].

**Latency-model validation (T6).** Timing the real adaptive pipeline showed that the
first overhead estimate (0.09 ms; features + MLP only) missed the latency-model lookup.
With the full decision-path overhead (0.23–0.26 ms) real violation rates match
simulated ones within about 1 percentage point. Real median latencies are still 0.1–0.3 ms
higher than simulated, so the simulation remains optimistic about latency. With the incomplete overhead the learned selector had appeared to score 0.381;
the correction removed more than half of its advantage over always-light.

### 7.5 Closed-loop simulation (T7; classification metrics above are proxies, these are task metrics)

Success rate over 9 budgets × 300 episodes: learned 0.267, medium 0.257, rules 0.243,
confidence 0.239, light 0.179, heavy 0.153 (40% timeouts from missed deadlines), oracle
0.414. Collision rates: 0.06–0.17. Most failures are "stuck" (false hazard detections
block all paths). At T = 1 thread, D = 2 ms, always-medium (≈0.25) beat the learned
selector (≈0.17).

### 7.6 Generalisation (T8)

Without retraining or retuning, the learned selector's margin over the best non-learned
strategy is +0.0028 for unseen severities, +0.0042 for T = 3, +0.0084 for unseen deadlines
and +0.0120 for both. Under the unseen corruption type (occlusion) it scores 0.4984 vs
0.5157 for always-light (−0.0173). Its correctness estimates for medium/heavy degrade
(AUROC 0.837 → 0.70; ECE 0.004–0.006 → 0.14–0.15). The direct utility-regression variant
never beats the decomposed one by more than 0.0007.

### 7.7 Ablations and sensitivity (T9)

Without environment features the selector's utility is 0.3628, equal to always-light
(0.3633). Without confidence features it is 0.3690; ignoring the thread budget gives
0.3698; dropping latency penalties gives 0.3680. Logistic regression as the correctness
model gives 0.3637. 400 training images already give 0.3708 (4,000: 0.3729). When compute
is expensive (λ = 0.3), the learned selector (0.313) is worse than always-light (0.336).

## 8. Discussion

**RQ1 / H1, H2 (supported).** On this hardware and with these deadlines, the most accurate
model is the worst static choice: it gives the right answer more often but too late.
"Better model" is not a well-defined property without a budget.

**RQ2 / H3 (supported).** Latency budgets determine which models are even feasible.
Environmental conditions change both which model is most accurate and how trustworthy its
confidence is. Larger models became the most over-confident under corruption, which
undermines confidence-based escalation (the cascade was Pareto-dominated at every τ).

**RQ3 / H4 (weakly supported).** The learned selector was the best deployable strategy in
distribution, but the improvement over a two-threshold rule is +0.003 utility. A
statistically clear difference is not necessarily a practically important one. The
oracle gap (0.087) shows the bottleneck is per-sample information, not the decision rule:
the features predict correctness with AUROC ≈ 0.84, not ≈ 1.

**RQ4 / H5 (supported for type shift; budgets generalise).** Budgets generalise because
they enter the decision through measured latency rather than learned weights. Unseen
corruption types do not: the selector's probabilities are only as good as its training
conditions.

**RQ5 (when adaptivity fails).** (i) Under unseen corruption types. (ii) When the deadline
leaves no room to escalate, so the decision overhead is pure cost. (iii) When compute is
expensive relative to the accuracy gained. (iv) When the utility does not match the
downstream task, as in the simulation, where waiting is cheap.

**RQ6.** Reproducible measurement required: real latency measured under controlled thread
budgets; per-sample predictions saved once and reused; common random numbers; and
validating the simulation against real end-to-end timing. The last step changed the
conclusions noticeably.

## 9. Failure analysis

- Confident errors: under low light, 35% (medium) and 27% (heavy) of errors had
  confidence ≥ 0.9, against 3% for light. Noisy images are often confidently classified
  as "frog" by the heavy model (`day06/failure_examples_confident_errors.png`).
- Selector decisions (seed 0): 23.8% escalated; 8.1% unnecessary escalations, 1.6%
  harmful escalations, 3.0% missed escalations, 0.2% deadline misses.
- Static beats learned in 9 of 23 analysed slices: all D = 1 ms budgets and D = 2 ms at
  1–2 threads (−0.006 to −0.027), the noise / low-light / motion-blur conditions
  (−0.007 to −0.008) and occlusion (−0.017).

## 10. Limitations

- CIFAR-10 at 32×32 is a proxy. Robotic perception involves detection, depth, temporal
  context and much larger inputs.
- Single perception seed; reduced training (heavy only 10 epochs), so the heavy-vs-medium
  accuracy gap (1.3 points) partly reflects the training budget.
- One CPU in a VM; latency drifted between runs (heavy at 4 threads: 2.83 ms on Day 02 vs
  2.15 ms on Day 03). Thread budgets are a narrow model of contention.
- The low-light corruption was too severe at every level. It was not retuned, to avoid
  using test results for design.
- Per-sample latencies in system evaluation are resampled from measured distributions
  (validated against real timing, still slightly optimistic).
- The simulation is symbolic. Its class-to-hazard mapping is arbitrary, and it was not
  used to tune anything. No physical robot was used.
- Full mode (longer training, 3 perception seeds) was defined but **not executed**.

## 11. Future work

Run full mode; recalibrate low light on scheduler partitions; add an out-of-distribution
signal (e.g. feature-space distance) so the selector can fall back to a safe static policy;
gate the selector off when no escalation can meet the deadline; reduce decision overhead;
train the selector on the downstream task objective; repeat on a robotics dataset and on
an embedded GPU (e.g. Jetson); compare with early-exit architectures.

## 12. AI-assisted development

The project was implemented with an AI assistant (Claude, Anthropic) working from the
project owner's written research brief. Commit messages originally carried an
`Assisted-by` trailer, removed at the owner's request before publishing; this section is
the disclosure.

**What the project owner did during development (as recorded):** wrote the research brief,
requirements and milestone structure; downloaded the CIFAR-10 archive; chose the commit
author identity.

**Independent review by the project owner:** *not yet recorded.* The owner should complete
the checklist below before presenting the work as their own understanding, and update this
section honestly:

- [ ] Read and can explain `src/scheduler/utility.py` and `docs/utility_function.md`
- [ ] Re-ran `pytest` and at least one experiment script end-to-end
- [ ] Checked the leakage rules in `METHODOLOGY.md` §4 against the code
- [ ] Verified two report numbers against `results/quick/` by hand
- [ ] Worked through `LEARNING_GUIDE.md` and its discussion questions

## References

See `LITERATURE_REVIEW.md` (all entries checked against original sources).
