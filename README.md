# Beyond Model Accuracy

**Investigating the reliability of resource-constrained autonomous robotic systems.**

An independent, undergraduate-level experimental research project on the gap between
*model-level* accuracy and *system-level* reliability. It asks whether a higher-accuracy
perception model actually yields better decisions when predictions must arrive before a
deadline on limited hardware, and whether a small learned selector that picks a
perception model per input can do better than fixed choices.

> Status: in progress. See [`docs/milestones.md`](docs/milestones.md) for the milestone
> tracker and [`docs/research_log.md`](docs/research_log.md) for the development log.
> This is not published research and makes no novelty claim.

## Repository layout

```text
configs/   experiment configurations (base + smoke / quick / full modes)
src/       library code (data, models, training, corruptions, benchmarking,
           scheduler, baselines, simulation, evaluation, analysis, utils)
scripts/   command-line entry points for every experiment
tests/     pytest suite (lightweight, CPU-only, no dataset download)
results/   small machine-readable experiment outputs (CSV / JSON)
figures/   plots generated from results/
report/    research report
docs/      research log, milestone tracker, environment record
```

## Documents

- [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md): motivation, research questions, hypotheses
- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md): related work, with verified citations
- [METHODOLOGY.md](METHODOLOGY.md): experimental design, data partitions, metrics
