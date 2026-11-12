# Research Proposal

## Beyond Model Accuracy: Investigating the Reliability of Resource-Constrained Autonomous Robotic Systems

Independent undergraduate research project. Not peer-reviewed and makes no novelty claim.
The adaptive-inference ideas studied here are established in the literature
(see `LITERATURE_REVIEW.md`). The contribution is a small, transparent and reproducible
experimental study of them under explicit deadline and CPU constraints.

---

## 1. Motivation

Perception models are usually compared by standalone test accuracy. An autonomous robot,
however, consumes predictions inside a control loop: a prediction that arrives after the
control deadline is as useless as a wrong one, and sometimes worse, because the robot has
either acted on stale information or waited. A robot also has a fixed compute and energy
budget that is shared with other processes, and its sensors see conditions (darkness,
motion blur, sensor noise, occlusion) that differ from curated training data.

So a more accurate but more expensive model does not automatically make a more reliable
system. This project measures that gap in a controlled way and tests whether a small
learned *model selector* can choose, per input and per compute budget, the perception
model that maximises a system-level utility.

## 2. Research questions

- **RQ1.** Does higher standalone model accuracy necessarily lead to better autonomous
  system performance?
- **RQ2.** How do inference latency, environmental uncertainty, and computational
  constraints influence the effectiveness of machine learning models?
- **RQ3.** Can a learning-based adaptive model selector achieve better
  accuracy-efficiency trade-offs than static model selection?
- **RQ4.** Can adaptive model selection generalise to previously unseen environmental
  conditions and computational budgets?
- **RQ5.** Under what conditions does adaptive machine learning fail to improve
  system-level reliability?
- **RQ6.** How can the gap between model-level intelligence and system-level autonomy be
  investigated through reproducible experiments?

## 3. Hypotheses

These are questions to test, not expected conclusions. Each is paired with the measurement
that could falsify it.

| ID | Hypothesis | Falsified if |
|---|---|---|
| H1 | Higher model accuracy does not necessarily maximise deadline-aware correctness under computational constraints. | The most accurate model also has the highest deadline-aware accuracy at every tested deadline and thread budget. |
| H2 | Computationally expensive models may perform worse under strict real-time budgets. | The heavy model's deadline-aware accuracy is never below a cheaper model's at any tested budget. |
| H3 | Environmental uncertainty influences the relative suitability of different perception models. | The ranking and accuracy gaps between models are unchanged across corruption types and severities. |
| H4 | A trained adaptive selector may improve accuracy-efficiency trade-offs over fixed-model and rule-based strategies. | The learned selector's utility is not significantly above the best static and rule-based strategies on the held-out test partition. |
| H5 | Learned adaptive policies may degrade under distribution shift. | Selector performance on unseen corruptions, severities and budgets matches in-distribution performance. |

## 4. Approach (summary; full detail in METHODOLOGY.md)

1. Train three convolutional classifiers of increasing cost (light, medium, heavy) on
   CIFAR-10, used as a **proxy** perception task.
2. Benchmark each under synthetic corruptions (noise, motion blur, low light, contrast,
   occlusion) and measure real batch-1 CPU latency under several thread budgets.
3. Record per-sample predictions, confidences and latencies on a held-out *scheduler*
   partition, never used to train the perception models.
4. Train a small MLP that estimates each model's probability of being correct from cheap
   features (image statistics, the light model's confidence and entropy, deadline and
   thread budget). Combine it with measured latency distributions to choose the model with
   maximum expected utility.
5. Compare against static, confidence-threshold, rule-based and oracle strategies on an
   untouched test partition. Then test generalisation, run ablations and analyse failures.
6. Where feasible, connect perception to a simple closed-loop navigation simulation in
   which wrong or late predictions change the robot's behaviour through a documented
   mechanism.

## 5. Scope and explicit limitations

- **CIFAR-10 is a proxy.** 32x32 object classification does not measure robotic
  navigation. Results about deadlines and selection transfer only in structure, not in
  magnitude.
- **No physical robot.** Any robot results come from a simplified simulation and are
  labelled as such.
- **CPU only.** Latencies are measured on one laptop CPU (Linux VM, 4 logical cores).
  Thread-count budgets are real measurements. Deadlines are imposed budgets.
- **Compute-limited training.** Models are trained from scratch for a small number of
  epochs. Absolute accuracies are below published CIFAR-10 results; relative comparisons
  are the object of study.

## 6. Expected outputs

Code, configurations, per-sample result files, figures, a research report with all numbers
traced to experiment outputs, a learning guide, and an automated test suite.
