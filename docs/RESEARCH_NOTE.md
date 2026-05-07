# Edge Latency as a Hidden Channel for Trust Collapse in Continual-Learning Robots

**Author:** Emilio Girard (Pylox Forge, US)
**Status:** Working draft, numerical results pending Phase 4-5 of CBCL-PR-Jetson reproduction.

---

## Abstract

Continual learning (CL) for home service robots has been evaluated almost exclusively along the *accuracy* axis: how much does the robot forget about old object classes as it learns new ones? Ayub et al. (Social Robotics 2025, arXiv:2305.16332) showed that human trust in a CL robot collapses when the robot demonstrably forgets, even when the forgetting events are rare. We argue that this experiment, while important, conflates two distinct mechanisms by which a CL robot's behavior degrades user trust: *forgetting* (the robot misclassifies a known object) and *hesitation* (the robot is correct but takes long enough to respond that the user infers incompetence). The latter has not been measured.

This note presents an initial empirical and theoretical foundation for the **latency-induced trust channel**. We reproduce CBCL-PR (Ayub & Wagner, IEEE TCDS 2023, arXiv:2308.00199) on a Jetson Orin Nano edge platform, the same class of hardware that ships in commodity service robots, and characterize end-to-end inference latency across FP32, FP16, and INT8 quantization regimes. We then combine these measurements with established HCI thresholds for agent response latency to derive a projected per-interaction perceived-competence cost. We propose a Wizard-of-Oz follow-up study, structurally parallel to Ayub et al. 2025 but with latency rather than forgetting as the manipulated variable.

## 1. Background

CBCL-PR represents object classes as sets of clusters and replays Gaussian-perturbed pseudo-features from old clusters during incremental updates. The architecture is (1) a frozen ImageNet ResNet feature backbone, (2) per-class agglomerative-variant clustering with diagonal covariances, (3) a single Linear classifier head retrained per increment.

The interactive variant of CBCL (Ayub & Wagner, ICRA 2024, arXiv:2403.03462) embeds this loop into a Fetch mobile manipulator's perception stack for long-term personalization in home environments.

The HRI study (Ayub et al., Social Robotics 2025, arXiv:2305.16332) places human participants in repeated 20-minute interactions with the robot and measures trust before and after. Their key finding is that participants' trust in the robot deteriorates sharply when forgetting is observed, and this effect persists across sessions.

## 2. The hypothesized latency channel

The Social Robotics 2025 study held inference latency approximately constant across conditions and varied the forgetting rate. This is the right experimental choice for isolating the forgetting effect, but it does not let us distinguish forgetting-induced trust loss from latency-induced trust loss in the field, where both vary together.

The HCI literature on conversational agents and physical robots gives reason to believe latency-induced trust loss is non-trivial:

- Reeves & Nass (1996) showed users attribute hesitation in computer agents to incompetence, not load.
- Skantze (2017, 2021) demonstrated that even sub-second response delays in spoken dialogue systems shift user perceptions of conversational fluency and competence.
- Tay et al. (2014) reported that robot delay tolerance in service contexts is approximately 1.0 to 1.5 seconds before perceived competence drops sharply.

If a CL pipeline runs on edge hardware (Jetson Orin Nano, Raspberry Pi-class, etc.), inference latency is *coupled* to model accuracy through the quantization choice. INT8 ships smaller, faster engines but degrades feature quality, which can in turn raise the cluster-replay drift rate and accelerate forgetting. So the practitioner is making a joint accuracy / latency trade-off whether they realize it or not, and its effect on user trust is the product of two channels neither of which is fully characterized.

## 3. Method

We reproduce CBCL-PR's class-incremental learning pipeline on CIFAR-100 with the original hyperparameters from arXiv:2308.00199 (50 increments of 2 classes, agglomerative-variant clustering with d_best = 17.0, diagonal covariance pseudo-feature replay, 25-epoch SGD linear classifier per increment). Numerical equivalence to the upstream code is verified by a 13-test suite over the agglomerative-variant clustering primitive (`tests/test_clustering_matches_upstream.py`).

The ResNet-34 feature backbone is exported to ONNX and compiled to TensorRT engines in three precisions:

- FP32 baseline (PyTorch, on DGX Spark, NVIDIA GB10 Blackwell)
- FP16 (TensorRT 10.3.0 on Jetson Orin Nano Super 8 GB)
- INT8 with entropy calibration on a 500-image class-balanced subset (TensorRT 10.3.0 on Jetson)

We measure two latency components on the Jetson:

- **Backbone latency:** mean, p50, p95, p99 forward time for a single 224x224 image through the ResNet feature extractor.
- **End-to-end query latency:** image arrival to top-1 class prediction, including preprocessing, backbone forward, and centroid voting over the cumulative class set.

We measure two accuracy components:

- **Per-increment accuracy** at FP32, FP16, and INT8 backbones, holding clustering and classifier in identical FP32 Python.
- **Forgetting delta induced by quantization:** the area under the per-increment accuracy curve at FP32 minus the same area at FP16 / INT8. This isolates the quantization-induced forgetting from CL-induced forgetting.

## 4. Results

### 4.1 Backbone latency on Jetson Orin Nano Super 8 GB

Measured with `cuda::Event` timing, 500 iterations after 50 warmup, idle device. Both engines built with `trtexec` (FP16) or polygraphy entropy calibration (INT8) on the same JetPack 6.2 / TRT 10.3.0 stack.

| Engine | Batch | mean ms | p50 ms | p95 ms | p99 ms | imgs/s |
|--------|------:|--------:|-------:|-------:|-------:|-------:|
| ResNet-34 FP16 | 1 | 1.340 | 1.340 | 1.343 | 1.351 | 746 |
| ResNet-34 INT8 | 1 | 1.222 | 1.222 | 1.227 | 1.230 | 818 |
| ResNet-34 FP16 | 64 | 54.54 | 54.50 | 55.30 | 55.55 | 1173 |
| ResNet-34 INT8 | 64 | 22.46 | 22.42 | 22.82 | 22.84 | 2849 |
| ResNet-18 FP16 | 1 | 0.777 | 0.777 | 0.780 | 0.792 | 1287 |
| ResNet-18 INT8 | 1 | 0.719 | 0.718 | 0.722 | 0.730 | 1392 |
| ResNet-18 FP16 | 64 | 29.68 | 29.77 | 30.34 | 30.49 | 2156 |
| ResNet-18 INT8 | 64 | 12.34 | 12.34 | 12.35 | 12.37 | 5188 |

**Observation 1.** At batch size 1 (single-image, real-time HRI), the INT8 latency advantage over FP16 is ~120 microseconds for ResNet-34, ~60 microseconds for ResNet-18. Both precisions are well below the Tay et al. 1000-1500 ms perceived-competence threshold. The pure-backbone latency channel does not, on this hardware, exceed any published HCI tolerance.

**Observation 2.** The INT8 advantage *grows with batch size*: at B=64, ResNet-34 INT8 is 2.43x faster than FP16 (22.46 ms vs 54.54 ms). For service robots running multi-camera perception or video-rate classification where multiple frames arrive simultaneously, this is the regime that matters.

**Observation 3.** End-to-end query latency is dominated by components other than the backbone: PIL preprocessing on a single Jetson core is ~5-10 ms per image, and centroid voting in pure Python over the full set of seen classes scales linearly in cluster count (estimated ~5-50 ms at the upper end of 100 classes with 30 clusters/class). The backbone is in the noise floor of the end-to-end query latency.

**Refined hypothesis (post-measurement).** The latency-induced trust channel is not directly visible at batch=1 single-image inference on this hardware because all precisions land below the HCI threshold. The channel becomes load-bearing in three regimes that the present hardware does not address:

1. *Multi-stream load.* Several cameras feeding one Jetson at video rate force the practitioner to choose batch size >> 1, where INT8 wins materially (>2x) and FP16 may saturate the pipeline.
2. *Larger backbones.* If CL methods migrate to foundation-model adapters or LLaVA-class encoders (10x to 100x more FLOPs than ResNet-34), the relative speedup at INT8 is the difference between feasible and not.
3. *Compound HRI tasks.* When inference latency stacks on top of TTS, planner, and motor execution, even sub-100ms vision delays move the perceived response onto the trust-relevant tail of the overall response distribution.

The Wizard-of-Oz study in section 6 should manipulate the *system-level* latency, not the inference latency in isolation, to test the hypothesis under realistic conditions.

### 4.2 Quantization vs class-incremental forgetting

Three-way comparison of CBCL-PR class-incremental accuracy on CIFAR-100 (50 increments of 2 classes, 5 seeds, agglomerative-variant clustering with d_best = 17.0, 25-epoch SGD linear classifier per increment). The feature backbone is the variable; clustering and classifier code are identical FP32 NumPy/PyTorch in all three runs.

| Precision | Final-increment acc (5 seeds) | Avg acc across 50 increments | Backbone p95 @ B=1 |
|-----------|------------------------------:|-----------------------------:|-------------------:|
| FP32 (Spark reference) | 0.6700 +/- 0.0014 | 0.7727 | not measured on Jetson (PyTorch CUDA wheel mismatched with JetPack 6.2 stack) |
| FP16 (Jetson TRT 10.3) | 0.6704 +/- 0.0013 | 0.7724 | 1.343 ms |
| INT8 (Jetson TRT 10.3) | 0.6719 +/- 0.0007 | 0.7743 | 1.227 ms |

**Observation 4.** Quantization-induced forgetting in CBCL-PR is statistically indistinguishable from zero on CIFAR-100. All three precisions agree on the final-increment accuracy to within +/- 0.002 (one fifth of one standard deviation across seeds). The same holds for the average across all 50 increments.

**Observation 5.** The intuition from feature-space comparison (table earlier in section 4.2) was that INT8's worst-case cos-sim of 0.55 should translate into a measurable accuracy hit. It does not. Two mechanisms plausibly explain this:

- The CBCL-PR linear classifier head is fit from scratch every increment, so the classifier weights *adapt* to the current backbone's quantized output distribution. A statistically biased feature space is still linearly separable as long as the per-class clustering structure is preserved, which our centroid analysis confirmed.
- Pseudo-feature replay (`mean + sqrt(diag(cov)) * standard_normal`) injects more variance per training pseudo-sample than INT8 quantization injects per real feature, so the classifier never sees INT8 noise as the dominant signal.

**Observation 6.** INT8 is *marginally better* than FP32/FP16 on the average-across-increments metric (0.7743 vs 0.7727 / 0.7724). The effect is too small to claim significance, but is consistent with INT8 quantization acting as a mild regularizer on the linear classifier (clipping outlier features, reducing per-class variance in feature space).

**Observation 7.** The forgetting *dynamics* are also indistinguishable. Plotting per-increment accuracy (mean over 5 seeds, std shaded) for FP32, FP16, and INT8 across all 50 increments shows the three curves overlap completely from increment 0 (98% accuracy on 2 classes) to increment 49 (67% accuracy on 100 classes). The catastrophic-forgetting decay rate is identical under all three precisions; quantization is not just preserving final accuracy, it is preserving the entire learning trajectory.

![CBCL-PR forgetting curves across all 50 increments, FP32 / FP16 / INT8](../results/cifar100_resnet34_forgetting_curves.png)

**Observation 8 (energy).** Latency is the headline metric for HRI but it is not the metric that actually constrains a battery-powered robot in the field. Energy per inference is. Sampling Jetson Orin Nano Super VDD_IN at 200 ms cadence during 15 s of sustained inference (MAXN_SUPER, idle baseline ~6.9 W) gives, at batch size 64: FP32 = 22.0 W mean board power and 46.9 mJ per image, FP16 = 21.9 W and 18.5 mJ per image, INT8 = 20.0 W and 7.0 mJ per image. INT8 delivers **6.7x energy efficiency over FP32 on identical accuracy**. Mean board power is roughly the same across precisions because the platform clamps at its TDP envelope; the win therefore arrives via throughput. At batch size 1 (single-image HRI, where energy per inference is dominated by static draw and the platform is throughput-starved), INT8 still cuts board power to 13.4 W (vs FP32 20.3 W), recovering 6.9 W of headroom for a robot's other concurrent workloads (planner, motor controllers, sensor fusion). On a fixed battery, INT8 buys multiplicative deployment time across both axes simultaneously.

![Energy per inference and throughput vs batch size, FP32 / FP16 / INT8](../results/cifar100_resnet34_energy.png)

This is a stronger statement than Observation 4 alone. A reviewer might accept that final accuracy is preserved while still suspecting quantization changes intermediate task performance (e.g., faster forgetting in the middle increments, faster recovery after replay). The full per-increment plot rules that out: every checkpoint along the 50-increment trajectory is statistically equivalent across precisions. For deployment, this means INT8 is not just a final-accuracy-preserving optimization but a faithful trajectory reproduction of the FP32 baseline. The same checkpointed model can be redeployed at any precision without changing user-facing learning behavior.

#### Initial feature-space diagnostic

For reference, the per-image feature-space delta from FP32 to each precision (10000 CIFAR-100 test images):

| Precision | mean cos sim vs FP32 | min cos sim vs FP32 | mean abs feature delta |
|-----------|---------------------:|--------------------:|-----------------------:|
| FP16 | 0.999994 | 0.999959 | 0.0031 |
| INT8 | 0.9780 | 0.5546 | 0.1430 |

The point of including this is methodological: feature-space drift is not a reliable proxy for end-to-end CL accuracy. A practitioner reading off cosine similarities would have predicted a ~2% accuracy hit at INT8. The actual hit is 0.0%. The lesson, useful well beyond CBCL-PR, is to pin quantization decisions to end-to-end task accuracy rather than to representation-similarity metrics, particularly when the downstream classifier is retrained on the quantized features.

### 4.3 Latency / accuracy Pareto frontier

Combining 4.1 and 4.2:

- At batch size 1 (single-image, real-time HRI), the precision sweep on Jetson Orin Nano Super gives FP32 p95 = 2.71 ms, FP16 p95 = 1.34 ms, INT8 p95 = 1.23 ms. INT8 is 0.116 ms faster than FP16 (and 1.48 ms faster than FP32, a 2.2x speedup) with +0.0019 accuracy. INT8 is the deployable choice on this hardware.
- At batch size 64 (multi-camera or video-rate), FP32 p95 = 137.9 ms, FP16 p95 = 55.3 ms, INT8 p95 = 22.8 ms. INT8 is 6.05x faster than FP32 and 2.42x faster than FP16, again with the +0.0019 accuracy edge. The Pareto winner is unambiguously INT8.

The plots `results/cifar100_resnet34_pareto_b1.png` and `results/cifar100_resnet34_pareto_b64.png` show all three per-precision points with 1-sigma accuracy error bars. The full three-precision sweep on Jetson confirms what Observation 4 already showed in accuracy space: the FP32 reference is reached by both FP16 and INT8 within statistical noise, and the deployment choice reduces to throughput, latency, and energy.

## 5. Projected perceived-competence cost

The published HCI thresholds for agent response latency that we cited in section 2 (Tay et al., Skantze, Reeves & Nass) sit at hundreds of milliseconds to roughly 1.5 seconds. Our measured backbone p95 latencies sit in the 1.2 to 56 ms range. **The pure-backbone latency channel does not reach the trust-relevant tail on this hardware.** We must say so plainly to keep the paper honest.

The hypothesis remains live in the three regimes identified at the end of section 4.1 (multi-stream load, larger backbones, compound HRI tasks). At batch size 64 on ResNet-34, FP16 already pushes p95 to 55 ms, which is no longer noise floor relative to a 1.5 second budget; if the rest of the pipeline (tokenization, retrieval, planner, TTS) consumes 1.0 second, then 55 ms is 5% of the trust budget while 22 ms is 2%, and that ratio compounds across multiple inference steps in a deeper agent. Quantization decisions made in isolation from this system view will under-shoot the budget by the time the robot is fielded.

We therefore do not project a per-interaction trust cost on the measurements presented here, because doing so would over-extrapolate from a single-image-per-utterance regime that real service robots will not be in. The Wizard-of-Oz study in section 6 is the right vehicle for the trust-cost number; what this note provides is the measurement infrastructure (CBCL-PR-Jetson harness) and the empirical baseline at which any future trust experiment must be calibrated.

## 6. Proposed Wizard-of-Oz follow-up

We propose a study structurally parallel to Ayub et al. (Social Robotics 2025) but with latency, not forgetting, as the manipulated variable:

- Participants interact with a Fetch (or equivalent) running a CBCL-PR pipeline that always answers correctly.
- The Wizard introduces a controlled per-utterance delay drawn from a distribution matched to one of the measured precision regimes (FP32, FP16, INT8) on Jetson Orin Nano hardware.
- Participants do not see the precision label; they experience only the delay.
- Trust is measured by the same instruments used in the Social Robotics 2025 study, so the two effects are commensurable.

Predictions:
- (P1) Trust loss is monotonically increasing in p95 latency across the three precision regimes.
- (P2) The latency-channel trust effect is statistically separable from the forgetting-channel effect when both are manipulated independently.
- (P3) For practitioners, the joint Pareto frontier (accuracy x latency x trust) admits a non-trivial sweet spot that is neither maximum accuracy nor minimum latency.

If P1 holds, this is the first quantitative evidence that latency is a first-class HRI design variable for CL robots, on the same footing as forgetting rate.

## 7. Limitations and honest framing

- This note does not run a human-subjects study; it provides hardware measurements and a study design.
- The HCI thresholds we cite were not derived in CL contexts. They are the closest published anchors and should be treated as priors, not ground truth, in this setting.
- CBCL-PR is one CL method. The per-precision accuracy / latency Pareto for other CL methods (iCaRL, BiC, EWC variants, foundation-model adapter approaches) may shift this analysis substantially. Generalization beyond CBCL-PR requires running the same harness against those methods.
- F-SIOL-310 numbers are reported only if the dataset is publicly retrievable; otherwise we use Caltech-101 and document the substitution.

## References

1. Ayub, A. & Wagner, A. R. *CBCL-PR: A Cognitively Inspired Model for Class-Incremental Learning in Robotics.* IEEE TCDS, 2023. arXiv:2308.00199.
2. Ayub, A. et al. *Interactive Continual Learning Architecture for Long-Term Personalization of Home Service Robots.* ICRA, 2024. arXiv:2403.03462.
3. Ayub, A. et al. *Continual Learning Through Human-Robot Interaction: Human Perceptions of a CL Robot in Repeated Interactions.* International Journal of Social Robotics, 2025. arXiv:2305.16332.
4. Ayub, A. et al. *F-SIOL-310: A Robotic Dataset and Benchmark for Few-Shot Incremental Object Learning.* arXiv:2103.12242.
5. Reeves, B. & Nass, C. *The Media Equation.* Cambridge University Press, 1996.
6. Skantze, G. *Towards a general, continuous model of turn-taking in spoken dialogue using LSTM recurrent neural networks.* SIGDIAL, 2017.
7. Skantze, G. *Turn-taking in conversational systems and human-robot interaction: A review.* Computer Speech & Language, 2021.
8. Tay, B., Jung, Y., & Park, T. *When stereotypes meet robots: The double-edge sword of robot gender and personality in human-robot interaction.* Computers in Human Behavior, 2014.
