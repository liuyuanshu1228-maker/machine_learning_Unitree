# Beyond Model Accuracy

**Investigating the reliability of resource-constrained autonomous perception.**

An independent, undergraduate-level experimental research project on the gap between
*model-level* accuracy and *system-level* reliability: when predictions must arrive before
a deadline on limited hardware, is a more accurate model actually better, and can a small
learned selector that picks a perception model per input do better than fixed choices?

> Not published research and no novelty claim. All results are from the **quick**
> execution mode (single perception seed) and are **preliminary**. CIFAR-10 is used as a
> proxy perception task; no physical robot was used.

## Key findings (test set, quick mode)

- **The most accurate model was the worst static choice.** Heavy (0.879 clean accuracy)
  missed 58% of deadlines across the tested budgets: utility −0.102 vs 0.363 for the
  light model (0.798 accuracy).
- **Environment changes which model is best and how trustworthy confidence is.** Under
  noise, blur and low light the light model was most accurate; larger models became the
  most over-confident (mean corrupted ECE 0.33–0.34 vs 0.22).
- **The learned selector was the best deployable strategy, by a small margin:** utility
  0.373 vs 0.370 for tuned rules (+0.003, 95% CI [0.002, 0.004]), with a 0.087 gap to a
  hindsight oracle.
- **It generalised to unseen budgets and severities but failed under an unseen
  corruption type** (occlusion: −0.017 vs always-light), and lost at tight deadlines,
  where its 0.25 ms decision overhead was pure cost.
- **Simulation is not reality:** validating the latency simulation against real timing
  revealed an under-measured overhead that had inflated the selector's apparent advantage.

Full write-up: [`report/REPORT.md`](report/REPORT.md); every number is in
[`report/tables_quick.md`](report/tables_quick.md), generated from `results/quick/`.

## Repository layout

```text
configs/   base.yaml + smoke / quick / full modes
src/       data, models, training, corruptions, benchmarking, scheduler (selector),
           baselines, simulation, evaluation, analysis, utils, pipeline.py
scripts/   one entry point per experiment (see docs/REPRODUCIBILITY.md)
tests/     90 CPU-only tests, no dataset needed (run in GitHub Actions)
results/   CSV/JSON outputs by mode     figures/  plots by mode and milestone
report/    REPORT.md, generated tables  docs/     log, milestones, method notes
```

## Documents

| Document | Contents |
|---|---|
| [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) | motivation, RQ1–RQ6, hypotheses H1–H5 with falsification criteria |
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | related work, verified references |
| [METHODOLOGY.md](METHODOLOGY.md) | design fixed before experiments: partitions, models, corruptions, budgets, metrics |
| [LEARNING_GUIDE.md](LEARNING_GUIDE.md) | every ML concept used, with maths, code pointers and questions |
| [docs/utility_function.md](docs/utility_function.md) | utility, expected-utility decision, loss justification |
| [docs/simulation_methodology.md](docs/simulation_methodology.md) | closed-loop simulation mechanism and caveats |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | setup, commands, seeds, artefacts, modes, known weaknesses |
| [docs/research_log.md](docs/research_log.md) | what was actually done, including mistakes and corrections |
| [docs/milestones.md](docs/milestones.md) | Day 01–07 tracker and checklists |

## Quick start

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest
# then place cifar-10-python.tar.gz in data/ and follow docs/REPRODUCIBILITY.md
```

## Development

Developed in seven sequential milestones (Day 01–07; stages, not calendar days). Git
timestamps are the real ones. All milestones were completed on 2026-12-16 (UTC).
Developed with AI assistance (Claude, Anthropic); see `report/REPORT.md` §12.

Licence: MIT.
