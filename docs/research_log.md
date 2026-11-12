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
