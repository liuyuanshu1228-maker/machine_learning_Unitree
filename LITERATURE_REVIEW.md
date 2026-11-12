# Literature Review

Focused review of the work this project builds on. Every entry below was checked against
its original source (publisher page, proceedings or arXiv record) during Day 01. Where an
item from the initial reading list turned out to be about something else, this is stated
rather than forcing it into the narrative.

## 1. Adaptive inference: spend computation where it is needed

**Early exiting.** Teerapittayanon, McDanel and Kung (2016) add side-branch classifiers to
a backbone network (BranchyNet), so that a sample can exit as soon as the branch's
prediction is confident enough. They evaluate on MNIST and CIFAR-10 and report CPU and GPU
speed-ups. The key idea used here is that *many inputs are easy and do not need the full
model*; the exit decision is driven by prediction confidence (entropy).

Huang et al. (2018) design MSDNet for two settings: *anytime* prediction (a hard
computational budget per sample) and *budgeted batch* classification (a fixed total
budget over a set of samples). Multi-scale feature maps and dense connectivity make early
classifiers competitive. MSDNet frames the trade-off this project studies: avoid spending
expensive computation on easy inputs while still handling hard ones.

Kaya, Hong and Dumitras (2019) describe "overthinking" in Shallow-Deep Networks: internal
classifiers are often already correct before the final layer, and further computation can
even turn a correct prediction into a wrong one. This is evidence that *more computation is
not uniformly better*, which is relevant to H1.

**Learned network selection.** Bolukbasi, Wang, Dekel and Saligrama (2017) are the closest
prior work to this project's selector. Besides adaptive early exit, they *learn a policy
that selects which network to evaluate for each example* (an ordered cascade from cheap to
expensive) and report large reductions in evaluation time with little accuracy loss on
ImageNet. This project's selector is a simplified, small-scale variant of the same idea.
The difference in emphasis is that the objective here includes explicit **deadlines** and
**real measured CPU latency under different thread budgets**, and that the selector is
tested for generalisation to unseen corruptions and budgets.

**Survey.** Han et al. (2021, IEEE TPAMI) survey dynamic neural networks, organising them
into sample-wise, spatial-wise and temporal-wise dynamic computation. This project falls
under *sample-wise* dynamic inference at the coarsest granularity: whole-model selection.

**Note on "Deep Learning with Dynamic Computation Graphs".** Looks, Herreshoff, Hutchins and
Norvig (2017) is about *dynamic batching* of networks whose graph structure differs per
input (e.g. tree-structured models), implemented in TensorFlow Fold. It is an efficiency
technique for structured inputs, **not** an input-adaptive accuracy/latency trade-off
method, so it is not a methodological basis for this project. It is listed only because it
was on the initial reading list.

## 2. Efficient architectures

He, Zhang, Ren and Sun (2016) introduced residual networks. ResNet-18/50 are standard
reference architectures; this project uses CIFAR-style ResNet-18 variants with reduced
width because full-width training was infeasible on the available CPU (see
`docs/research_log.md`).

Howard et al. (2019) design MobileNetV3 for mobile CPUs with hardware-aware architecture
search, with Small and Large variants for different resource levels. It was considered as
the light model but, at 32x32 input on this CPU, was slower than a plain three-layer CNN,
so it was not used as the cheap probe.

## 3. Confidence, calibration and uncertainty

Guo, Pleiss, Sun and Weinberger (2017) show that modern deep networks are often
**poorly calibrated**: confidence does not match empirical accuracy. They identify depth,
width, weight decay and batch normalisation as influencing factors, use Expected
Calibration Error (ECE) as the main metric, and find that temperature scaling is a simple
and effective fix. This matters here because the selector uses the light model's
confidence as an input feature, and confidence-threshold cascades assume confidence is
informative.

Hendrycks and Gimpel (2017) show that the maximum softmax probability is a useful
*baseline* signal for detecting misclassified and out-of-distribution examples: correct
predictions tend to have higher maximum softmax probability. This justifies the
confidence-based adaptive baseline (strategy D).

Ovadia et al. (2019) benchmark predictive uncertainty under dataset shift, including
corrupted images, and find that uncertainty quality degrades as shift increases. This
motivates H5 and the Day 06 tests of whether confidence-derived features stay informative
under unseen corruptions.

## 4. Selective prediction

Geifman and El-Yaniv (2017) build selective classifiers for deep networks: given a trained
network and a confidence score, choose a rejection threshold so that the risk on accepted
samples meets a target with high probability, trading off coverage. The analogy here is
direct: instead of *rejecting* a low-confidence input, the system *escalates* it to a more
expensive model, provided the deadline allows.

## 5. Robustness to common corruptions

Hendrycks and Dietterich (2019) introduce ImageNet-C and ImageNet-P, which benchmark
robustness to *common, non-adversarial* corruptions (noise, blur, weather, digital) at
several severities. This project's corruption suite (Gaussian noise, motion blur, low
light, contrast reduction, occlusion; five severities) follows the same principle on a
small scale. It is implemented independently and is **not** the official CIFAR-10-C
release, so absolute numbers are not comparable to published CIFAR-10-C results.

## 6. Gap addressed by this project

The adaptive-inference literature mostly measures FLOPs or average latency on a
fixed device. This project instead looks at:

1. **deadline-aware correctness** (a correct but late prediction counts as a failure);
2. **real compute budgets** (CPU thread counts, measured latency distributions rather than
   FLOPs);
3. **environmental shift** (corruptions), and whether a learned selector's decisions still
   hold under shift.

At undergraduate scale this is a reproducible case study, not a new method.

## References

- Bolukbasi, T., Wang, J., Dekel, O., & Saligrama, V. (2017). Adaptive Neural Networks for
  Efficient Inference. *Proceedings of the 34th International Conference on Machine
  Learning (ICML)*, PMLR 70, 527–536. arXiv:1702.07811.
- Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks.
  *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, 4878–4887.
  arXiv:1705.08500.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural
  Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*,
  PMLR 70, 1321–1330. arXiv:1706.04599.
- Han, Y., Huang, G., Song, S., Yang, L., Wang, H., & Wang, Y. (2021). Dynamic Neural
  Networks: A Survey. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
  arXiv:2102.04906.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image
  Recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
- Hendrycks, D., & Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common
  Corruptions and Perturbations. *International Conference on Learning Representations
  (ICLR)*. arXiv:1903.12261.
- Hendrycks, D., & Gimpel, K. (2017). A Baseline for Detecting Misclassified and
  Out-of-Distribution Examples in Neural Networks. *International Conference on Learning
  Representations (ICLR)*. arXiv:1610.02136.
- Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y.,
  Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3.
  *IEEE/CVF International Conference on Computer Vision (ICCV)*, 1314–1324.
- Huang, G., Chen, D., Li, T., Wu, F., van der Maaten, L., & Weinberger, K. Q. (2018).
  Multi-Scale Dense Networks for Resource Efficient Image Classification. *International
  Conference on Learning Representations (ICLR)*. arXiv:1703.09844.
- Kaya, Y., Hong, S., & Dumitras, T. (2019). Shallow-Deep Networks: Understanding and
  Mitigating Network Overthinking. *Proceedings of the 36th International Conference on
  Machine Learning (ICML)*, PMLR 97, 3301–3310. arXiv:1810.07052.
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical
  report, University of Toronto. (CIFAR-10 dataset.)
- Looks, M., Herreshoff, M., Hutchins, D., & Norvig, P. (2017). Deep Learning with Dynamic
  Computation Graphs. *International Conference on Learning Representations (ICLR)*.
  arXiv:1702.02181.
- Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V.,
  Lakshminarayanan, B., & Snoek, J. (2019). Can You Trust Your Model's Uncertainty?
  Evaluating Predictive Uncertainty Under Dataset Shift. *Advances in Neural Information
  Processing Systems 32 (NeurIPS 2019)*. arXiv:1906.02530.
- Teerapittayanon, S., McDanel, B., & Kung, H. T. (2016). BranchyNet: Fast Inference via
  Early Exiting from Deep Neural Networks. *23rd International Conference on Pattern
  Recognition (ICPR)*, 2464–2469. doi:10.1109/ICPR.2016.7900006.
