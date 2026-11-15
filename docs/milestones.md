# Milestone tracker

Milestones are sequential development stages (Day 01 to Day 07), **not calendar dates**.
Actual dates and times are those in the Git history and in `docs/research_log.md`.

| Milestone | Objective | Status |
|---|---|---|
| Day 01 | Research foundation, literature review, methodology, environment | complete |
| Day 02 | Data pipeline, perception models, supervised training baselines | complete |
| Day 03 | Corruption robustness and latency benchmarking | in progress |
| Day 04 | Learned (MLP) adaptive model selector | not started |
| Day 05 | System-level evaluation, baselines, closed-loop simulation | not started |
| Day 06 | Generalisation, ablation, failure analysis | not started |
| Day 07 | Research report, reproducibility, tests, CI | not started |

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
- [ ] Five reproducible corruptions x five severities
- [ ] Batch-1 latency under 1/2/3/4 CPU threads (real measurements)
- [ ] Per-sample predictions of all models under all conditions (sched + test)
- [ ] Accuracy, confidence, entropy and ECE vs severity
- [ ] Deadlines chosen from measured latency; static deadline-aware accuracy
