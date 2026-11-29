# Learning Guide

This guide explains every machine-learning idea used in the project, with the mathematics,
the place in the code where it is implemented, and how it connects to the research
questions. The goal is that you can explain, modify, reproduce and criticise each part
yourself. Each section ends with questions to check your understanding. Try to answer them
before reading the code again.

Notation: x is an input image, y ∈ {0,…,K−1} its label (K = 10), θ the model parameters,
f_θ(x) ∈ ℝ^K the logits, p = softmax(f_θ(x)) the predicted class probabilities.

---

## 1. Supervised learning

We have a dataset {(x_i, y_i)} drawn from an unknown distribution P(x, y) and want a
function that predicts y from x on **new** samples from the same distribution. We pick θ
to minimise the average loss on training data (empirical risk minimisation):

    θ* = argmin_θ (1/N) Σ_i ℓ(f_θ(x_i), y_i)

and estimate performance on data the model never influenced. That is why the project has
separate `train`, `val`, `sched_*` and `test` partitions (`src/data/partition.py`,
`METHODOLOGY.md` §4). If any test information leaks into a choice (weights,
hyperparameters, thresholds), the test score is no longer an unbiased estimate.

**In this project:** two supervised problems are stacked. (1) Image → class, for the
perception models. (2) Runtime features → "will model k be correct?", for the selector.
Problem (2) uses the *outputs* of problem (1) on data that problem (1) never trained on
(`sched_train`). Otherwise the targets would be optimistic, because every model fits its own training
images better than unseen ones (e.g. the heavy model's final training accuracy on
augmented images was 0.905 while its validation accuracy was 0.874).

*Questions.* Why would training the selector on the perception models' own training images
make it over-confident about them? Which partition would you use to choose the selector's
learning rate, and why not `test`?

## 2. Neural networks

A feed-forward network is a composition of affine maps and non-linearities:

    h_0 = x,   h_l = σ(W_l h_{l−1} + b_l),   f_θ(x) = W_L h_{L−1} + b_L

Without σ (e.g. ReLU, σ(z) = max(0, z)) the composition collapses to a single linear map.
The selector MLP (`src/scheduler/selector.py`, class `MLP`) is exactly this, with
`hidden=[128,128,128]` and dropout. `hidden=[]` gives logistic regression. Day 06 showed
that logistic regression gives no gain over a static policy (utility 0.3637 vs 0.3633),
while any MLP gives about 0.372. So the useful relationship between the features and
correctness is non-linear.

*Questions.* What function class does `hidden=[]` represent? Why can't it express
"escalate only when the image is dark AND the probe is unsure"?

## 3. Convolutional neural networks (CNNs)

A convolution layer applies the same small filter at every spatial position:

    (W * x)[c_out, i, j] = Σ_{c_in} Σ_{u,v} W[c_out, c_in, u, v] · x[c_in, i+u, j+v] + b[c_out]

This gives *weight sharing* (far fewer parameters than a dense layer on 3,072 pixels) and
*translation equivariance*. Pooling or stride-2 convolutions reduce resolution and widen
the receptive field. Batch normalisation standardises activations per channel using batch
statistics during training (running averages at inference), which stabilises training.

**Residual networks** (He et al., 2016) learn F(x) and output F(x) + x. The identity
shortcut lets gradients flow through many layers. `src/models/zoo.py` implements:
- `SmallCNN` (light): 3 conv-BN-ReLU-maxpool blocks, global average pooling, linear head.
- `ResNet18Cifar(width)`: 3×3 stem, 4 stages × 2 basic blocks, channels
  width·{1,2,4,8}. Width 64 is standard ResNet-18 (11.2 M parameters). This project
  uses width 16 (medium, 0.70 M) and 32 (heavy, 2.8 M) because of the CPU budget.

Cost scales roughly with width²: halving the width divides FLOPs by about 4. Measured
batch-1 latency does **not** scale that cleanly (2.15 ms vs 0.96 ms at 4 threads), because
small layers do not use all CPU cores efficiently.

*Questions.* Count the parameters of one 3×3 convolution from 32 to 64 channels (no bias).
Why is the stem 3×3 with stride 1 for CIFAR, unlike 7×7 stride 2 for ImageNet?

## 4. Forward propagation

Forward propagation evaluates the composition above layer by layer and stores
intermediate activations (needed for backpropagation during training).
`predict_logits` in `src/training/trainer.py` runs the forward pass in `eval()` mode
(batch-norm running statistics, no dropout) under `torch.no_grad()` (no activations stored
for gradients). That is faster and is what latency measurement times.

## 5. Backpropagation

Backpropagation is the chain rule applied in reverse order of the forward pass. For
h_l = σ(z_l), z_l = W_l h_{l−1} + b_l and loss ℒ:

    δ_l = ∂ℒ/∂z_l = (W_{l+1}^T δ_{l+1}) ⊙ σ'(z_l)
    ∂ℒ/∂W_l = δ_l h_{l−1}^T,   ∂ℒ/∂b_l = δ_l

Each gradient costs about as much as a forward pass, which is why training is roughly 3x
the cost of inference per image. `loss.backward()` in `train_chunk` performs this using
PyTorch's autograd. `tests/test_models.py::test_gradients_flow` checks that every
parameter receives a gradient.

*Question.* Why does ReLU, whose derivative is 0 or 1, help gradients pass through deep
networks compared with a sigmoid?

## 6. Gradient descent, momentum, learning-rate schedules

Plain gradient descent: θ ← θ − η ∇_θ ℒ. Mini-batch SGD estimates ∇ℒ from a random batch
of B = 128 images, which is noisy but cheap. **Momentum** accumulates a velocity
v ← μ v + ∇ℒ, θ ← θ − η v (μ = 0.9); **Nesterov** evaluates the gradient at the
look-ahead point. **Weight decay** adds (λ_wd/2)‖θ‖² to the loss (λ_wd = 5·10⁻⁴), pulling
weights towards zero. The **one-cycle** schedule (`OneCycleLR`) raises η from small to
η_max = 0.1 over the first 25% of steps, then anneals it with a cosine to almost 0.
This lets the model train quickly in few epochs. The light model's noisy early validation
loss in `figures/quick/day02/training_curves.png` is the high-η phase.

The selector uses **Adam**, which rescales each parameter's step by running estimates of
the gradient's first and second moments. It works well for small MLPs on tabular features.

*Questions.* What would happen to the final accuracy if the one-cycle schedule were cut
off halfway (as a time-limited job might)? How does `train_chunk` avoid that? (Hint: exact
resumption, `tests/test_training.py::test_resumption_matches_uninterrupted`.)

## 7. Cross-entropy loss

For one example with predicted probabilities p and true class y:

    ℓ_CE = −log p_y = −f_y + log Σ_k exp(f_k)

This is the negative log-likelihood of a categorical model, so minimising it is maximum
likelihood estimation. Its gradient with respect to the logits is simply p − e_y (predicted
minus one-hot), which is why it trains well.
**Binary cross-entropy** (used by the selector, one term per head k):

    ℓ_BCE = −[t log q + (1 − t) log(1 − q)],   q = σ(z)

Both are *strictly proper scoring rules*: their expected value is minimised only by the
true probability. That is the reason they produce probabilities that can be used inside an
expected-utility calculation (`docs/utility_function.md`).

*Question.* Why are three independent sigmoid heads used for "light / medium / heavy
correct" instead of a single softmax over the three models?

## 8. Model calibration

A model is calibrated if, among all predictions made with confidence c, a fraction c are
correct: P(ŷ = y | p̂ = c) = c. **Expected Calibration Error** (Guo et al., 2017) bins
predictions by confidence into M = 15 equal-width bins B_m:

    ECE = Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|

(`expected_calibration_error` in `src/evaluation/metrics.py`). Reliability diagrams plot
acc(B_m) against conf(B_m). Findings here: clean ECE is 0.018–0.025, but under corruption
it rises to 0.22 (light) and 0.33–0.34 (medium/heavy). The larger models stay confident
while being wrong. The selector's own probabilities are well calibrated in distribution
(ECE ≤ 0.011) but not under the unseen occlusion corruption (0.14–0.15).

*Questions.* Can a model with 50% accuracy be perfectly calibrated? What would its
reliability diagram look like? Why is ECE sensitive to the number of bins?

## 9. Predictive entropy

    H(p) = −Σ_k p_k log p_k,   0 ≤ H ≤ log K   (log 10 ≈ 2.30 nats)

H = 0 means all probability on one class, and log K means uniform. Together with the
maximum probability and the top-1/top-2 margin it is one of the light-probe features
(`probe_features`). Entropy uses the whole distribution, while the maximum probability
uses only its peak.

## 10. Uncertainty estimation

*Aleatoric* uncertainty is noise in the data itself (a blurred image may be truly
ambiguous). *Epistemic* uncertainty is the model's ignorance, large on inputs unlike the
training data. A single softmax output mixes the two and is known to be over-confident
under shift (Ovadia et al., 2019). Better estimates (ensembles, MC dropout, temperature
scaling) cost extra computation, which conflicts with the latency budget this project
studies. The project therefore uses only cheap signals (max-prob, entropy, margin, image
statistics) and measures how well they predict correctness (AUROC 0.83–0.84 in
distribution, 0.70 under occlusion).

*Question.* Which of the corruptions mostly adds aleatoric uncertainty, and which creates
inputs the model has never seen (epistemic)?

## 11. Adaptive inference

Instead of one fixed model, spend more computation only on inputs that need it. Variants
include early exits inside one network (BranchyNet, MSDNet, Shallow-Deep Networks) and
choosing between separate networks (Bolukbasi et al., 2017). This project uses the
second form with a cascade structure: the light model always runs as a probe, and a
selector decides whether to also run medium or heavy (`src/scheduler/`,
`src/evaluation/runner.py`). The probe and the decision are not free: Day 05 measured a
0.23–0.26 ms full decision path. At tight deadlines that overhead alone made the
adaptive system lose to always-light (Day 06).

## 12. Utility optimisation and decision theory

Choose the action with the highest **expected utility**:

    k* = argmax_k E[U_k] = argmax_k p_k · P(L_k ≤ D) − λ E[L_k]/D − μ P(L_k > D)

Expected utility requires *probabilities* (§7–8) and a *cost model*, here the measured
latency distributions (`SelectorLatencyModel`). Because correctness and latency are
treated as independent, the expectation factorises. This assumption holds because a fixed
CNN's runtime does not depend on image content; it was checked against real end-to-end
timings (`results/quick/system/latency_model_validation.csv`). That check is also how an
underestimated overhead was found and corrected.

## 13. Multi-objective optimisation

The project trades off accuracy, latency, deadline violations and compute. Two ways to
handle several objectives:
1. **Scalarisation**: combine them into one utility with weights (λ, μ). The answer then
   depends on the weights, and Day 06 shows the learned selector wins at λ = 0.1 but loses
   at λ = 0.3.
2. **Pareto analysis**: a strategy is *Pareto-optimal* if no other strategy is at least as
   good on every objective and strictly better on one. `pareto_front` in
   `scripts/analyze_failures.py` finds the non-dominated set in the (mean latency,
   deadline-aware accuracy) plane. The confidence cascade turned out to be dominated at
   every threshold.

*Question.* Why can't any choice of weights in a linear scalarisation recover points on a
non-convex part of a Pareto front?

## 14. Distribution shift

The test distribution differs from training: P_test(x) ≠ P_train(x) (covariate shift, e.g.
corruptions) or P(y|x) changes. Models and selectors trained on one distribution can
fail silently on another. The project trains the selector on clean images and four
corruption types at severities {1,3,5}, then tests on unseen severities (a mild shift: the
selector still helps) and an unseen corruption type, occlusion (a strong shift: the
selector's probabilities become miscalibrated and it loses to the static policy).

## 15. Generalisation

Generalisation is performance on data not used in fitting. Two levels appear here:
in-distribution generalisation (train → test images from the same conditions) and
out-of-distribution generalisation (new conditions or budgets). The budget dimension
generalises well by *design*: deadlines enter the decision analytically rather than as
learned inputs, so a new deadline needs no extrapolation. This is a useful general
lesson: put known structure into the model instead of learning it.

## 16. Experimental controls

- **Common random numbers:** every strategy is evaluated with the same latency draws and
  images, so differences are not due to sampling luck (`draw_latencies` with a fixed seed).
- **Fixed held-out test set** used only for final reports. Thresholds are tuned on
  `sched_val`.
- **Seeds:** 5 selector seeds; mean ± sd and 95% t-intervals; image-level paired bootstrap
  for strategy differences (images are the independent units, not budget rows).
- **Pre-registration in spirit:** deadlines, splits and utility weights were fixed before
  the corresponding experiments (`METHODOLOGY.md`, log entries).
- **Negative controls:** static policies; **upper bound:** the hindsight oracle.

*Question.* Why would bootstrapping over all 1.56 million (image × budget) rows produce
intervals that are too narrow?

## 17. Ablation studies

Remove one component at a time and measure the effect, keeping everything else fixed. Here
the ablations were: no environment features, no confidence features, no budget awareness,
no latency penalties, no adaptivity. An ablation measures how much the *system as built*
depends on a component, not how much the component could contribute in another design.

## 18. Accuracy–latency trade-offs

Larger models are usually more accurate and slower. With a deadline, what matters is
**deadline-aware accuracy** P(correct ∧ L ≤ D) = acc · F_L(D) for a fixed model. This is
a step function of D (`figures/quick/day03/deadline_aware_accuracy_static.png`). At 1 thread
with D = 4 ms, the most accurate model (heavy, median latency 4.96 ms) delivers almost
nothing on time while medium delivers about 0.87 on clean data. This is the clearest answer
to RQ1: higher standalone accuracy does not imply better system performance.

## 19. System-level reliability

Model-level metrics (accuracy, ECE) describe the classifier alone. System-level metrics
describe what the robot experiences: on-time correct outputs, missed deadlines, and in the
simulation, collisions, being stuck and time to goal. The project measures both and shows
they can disagree. In the grid-world, always-medium beats the utility-optimal selector at
1 thread / 2 ms, because the task penalises waiting less than the utility function
assumed. Choosing the system-level objective is part of the engineering problem, not a
detail.

---

## Research discussion questions

1. The heavy model was trained for 10 epochs and medium for 12. How would you design a
   fairer comparison of the models, and how might it change the answer to H1?
2. Low light was too severe at every level. Without touching the test set, how would you
   recalibrate its severities?
3. Under occlusion the selector's medium/heavy correctness estimates became over-
   confident. Propose a detection signal that could tell the selector "this input is
   unlike my training data", and estimate its runtime cost.
4. The decision overhead (0.25 ms) is large compared with the light model (0.21 ms at 4
   threads). Which parts of the decision path could be removed or precomputed?
5. If the robot's actual cost of a late answer is small (it just waits), how should μ be
   set, and what would that do to the selector at 1 thread / 2 ms?
6. The 10-class proxy task and the binary hazard task in the simulation reward different
   errors. How would you train the selector directly for the downstream task?
7. Which conclusions of this project would you expect to transfer to a Jetson-class GPU
   board, and which would not?
