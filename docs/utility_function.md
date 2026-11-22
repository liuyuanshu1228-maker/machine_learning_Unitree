# Utility function and selector formulation

## Decision problem

For each input image x, thread budget T and deadline D (ms), the system chooses a decision
k ∈ {light, medium, heavy}. Every learned or confidence-based strategy first runs the
light model as a **probe** (cheap, always affordable), computes features, and then either
answers with the probe's prediction (k = light) or additionally runs model k.

End-to-end latency of decision k:

    L_k = L_probe + o_T + 1[k ≠ light] · L_model_k

where o_T is the measured overhead of feature extraction and selector inference at
thread budget T (about 0.09 ms, `results/quick/scheduler/overheads.json`) and L are draws
from the measured batch-1 latency distributions (`artifacts/quick/latency/*.npy`).

## Realised utility

    U = 1[correct ∧ L ≤ D] − λ · L / D − μ · 1[L > D],   λ = 0.1, μ = 0.2

| Term | Meaning | Why |
|---|---|---|
| 1[correct ∧ L ≤ D] | a correct answer counts only if it arrives in time | a late perception result cannot be used by the controller tick it was meant for |
| −λ·L/D | compute cost relative to the budget | proxy for energy use and contention with other robot processes; makes "cheaper but equally good" strictly better |
| −μ·1[L > D] | penalty for missing the deadline | the controller must fall back to a safe action (stop, hold), which costs task progress |

With λ = μ = 0 the utility reduces to **deadline-aware accuracy**. The values λ = 0.1 and
μ = 0.2 were fixed in the methodology before experiments. Their effect is ablated on Day 06.

## Expected utility (what the selector maximises)

Because a fixed CNN's runtime does not depend on image content, correctness and latency
are treated as independent given the decision:

    E[U_k] = p_k · P(L_k ≤ D) − λ · E[L_k] / D − μ · (1 − P(L_k ≤ D))

- **p_k = P(model k correct | features)** is learned (next section).
- **P(L_k ≤ D)** and **E[L_k]** come from Monte-Carlo samples of L_k built from the
  measured latency distributions of the *seen* thread budgets. For an unseen budget the
  selector picks the seen budget whose median probe latency is closest (in log space) to
  the probe latency it has just observed.

The decision is k* = argmax_k E[U_k].

## Learning p_k

- Inputs: 6 runtime features (brightness, RMS contrast, log Laplacian variance; probe max
  probability, entropy, top-1/top-2 margin), standardised with `sched_train` statistics.
- Output: three logits, one per model; σ(logit) = p_k.
- Targets: measured correctness y_k ∈ {0,1} of each model on `sched_train` images under
  the seen conditions (clean + 4 corruption types × severities {1,3,5}).
- Loss: mean binary cross-entropy over the three heads,

      ℒ = −(1/3N) Σ_i Σ_k [ y_ik log p_ik + (1 − y_ik) log(1 − p_ik) ].

**Why BCE.** The decision rule multiplies p_k by an on-time probability and compares
across models, so p_k must be a *calibrated probability*, not just a ranking score. BCE is
a strictly proper scoring rule: its expected value is minimised by the true conditional
probability, so minimising it targets calibration directly. Three independent heads (not
a softmax over models) are needed because several models can be correct at once.

**Why budget features are not inputs to p_k.** Whether a model's prediction is correct
does not depend on the deadline or thread count. Budget enters only through the latency
terms, which are estimated from measurements rather than learned. This makes the
selector's behaviour at unseen deadlines exact rather than extrapolated.

## Direct alternative (F-direct)

An MLP with all 9 features (including log D, log₂ T and log probe latency) regresses the
realised utility of each decision with MSE (targets computed with sampled latencies).
It must learn the deadline/latency interaction from data. It is compared with the
decomposed selector on Day 04 (validation) and under unseen budgets on Day 06.
