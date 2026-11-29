# Milestone tracker

Milestones are sequential development stages (Day 01 to Day 07), **not calendar dates**.
Actual dates and times are those in the Git history and in `docs/research_log.md`.

| Milestone | Objective | Status |
|---|---|---|
| Day 01 | Research foundation, literature review, methodology, environment | complete |
| Day 02 | Data pipeline, perception models, supervised training baselines | complete |
| Day 03 | Corruption robustness and latency benchmarking | complete |
| Day 04 | Learned (MLP) adaptive model selector | complete |
| Day 05 | System-level evaluation, baselines, closed-loop simulation | complete |
| Day 06 | Generalisation, ablation, failure analysis | complete |
| Day 07 | Research report, reproducibility, tests, CI | complete |

## Completion checklists

### Day 01
- [x] Repository initialised, structure created
- [x] Hardware and software inspected and recorded
- [x] Isolated Python environment and pinned dependencies
- [x] Research questions and hypotheses
- [x] Literature review with verified citations
- [x] Dataset selection
- [x] Experimental methodology and metrics
- [x] Seeds and reproducibility requirements

### Day 02
- [x] Dataset loading with checksum verification (no automatic download)
- [x] Stratified, disjoint partitions; normalisation from train only
- [x] Vectorised augmentation (random crop + flip)
- [x] Light / medium / heavy models with parameter and size accounting
- [x] Resumable training loop (SGD + Nesterov, one-cycle LR, checkpointing)
- [x] Classification, calibration and confidence metrics
- [x] Baseline training runs, curves, and test-set evaluation with latency

### Day 03
- [x] Five reproducible corruptions x five severities
- [x] Batch-1 latency under 1/2/3/4 CPU threads (real measurements)
- [x] Per-sample predictions of all models under all conditions (sched + test)
- [x] Accuracy, confidence, entropy and ECE vs severity
- [x] Deadlines chosen from measured latency; static deadline-aware accuracy

### Day 04
- [x] Runtime-only features and leakage-safe targets (sched_train / sched_val)
- [x] Utility function and expected-utility decision rule (docs/utility_function.md)
- [x] Correctness MLP (BCE) with architecture comparison over 5 seeds
- [x] Direct utility-regression alternative (MSE)
- [x] Overheads measured and included in end-to-end latency
- [x] Validation decision-quality comparison against static policies

### Day 05
- [x] Strategies A-G with tuning on sched_val only
- [x] Test evaluation over seen conditions and budgets, 5 seeds, paired bootstrap
- [x] Real end-to-end latency validation; overhead measurement corrected and documented
- [x] Closed-loop grid-world simulation with an explicit perception-to-action mechanism
- [x] Clear separation of classification proxy metrics and simulation metrics

### Day 06
- [x] Generalisation: unseen corruption type, severities, thread budget, deadlines
- [x] Ablations: environment / confidence / budget features, latency penalties, adaptivity
- [x] Sensitivity: utility weighting, architecture, training-set size, tau, deadline sweep
- [x] Multi-seed statistics (5 seeds; 3 for the costlier sweeps)
- [x] Failure analysis: confident errors, unnecessary escalation, deadline failures,
      generalisation degradation, cases where static beats learned
- [x] Accuracy-efficiency Pareto frontier

### Day 07
- [x] Leakage, result-generation and configuration tests; GitHub Actions workflow
- [x] Unused-import cleanup
- [x] LEARNING_GUIDE.md
- [x] Research report with generated tables
- [x] Reproducibility guide (commands, seeds, artefacts, modes, weaknesses)
- [x] Claims reviewed against actual results; corrections logged
