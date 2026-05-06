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

*To be filled in after Phase 4 + 5 of CBCL-PR-Jetson complete.*

Expected sections:
- Table 1: per-precision backbone latency (mean, p50, p95, p99) on Jetson Orin Nano.
- Figure 1: accuracy-vs-class-count curves for FP32, FP16, INT8, with mean over 5 seeds and 1-sigma band.
- Figure 2: latency / accuracy Pareto plot, one point per (precision, classes seen).
- Table 2: quantization-induced forgetting delta vs CL-induced forgetting (decomposition).

## 5. Projected perceived-competence cost

*To be filled in after Phase 5 latency numbers land.*

Skeleton: combining the measured p95 latency at each precision with the Tay et al. competence-drop threshold and the Skantze fluency-shift onset, we project a per-interaction trust cost expressed as fraction of users who would observe the response as "delayed" relative to their tolerance. This is a back-of-envelope projection, not a measured quantity; the validation experiment is in section 6.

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
