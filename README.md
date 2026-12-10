# CBCL-PR-Jetson

A TensorRT FP16 / INT8 reproduction of [CBCL-PR](https://arxiv.org/abs/2308.00199)
(Ayub & Wagner, IEEE TCDS 2023) on Jetson Orin Nano, plus an ablation study
quantifying how feature-backbone quantization interacts with class-incremental
learning, and a short research note on a hypothesized latency channel for
trust collapse in human-robot interaction.

This repository is a faithful reimplementation of the original
[aliayub7/CBCL-PR](https://github.com/aliayub7/CBCL-PR) codebase, ported to
modern PyTorch and extended with TensorRT engine builds and on-device
benchmarks.

## Status

The CIFAR-100 ResNet-34 experiments (accuracy, latency, power, ablation) are complete and committed under `results/` and `benchmarks/`. The upstream audit is in [`docs/AUDIT.md`](docs/AUDIT.md). The F-SIOL-310 config (`configs/fsiol310_resnet18.yaml`) has no results yet, and `docs/REPRODUCIBILITY.md` has not been written.

## Hardware

| Phase | Device |
|-------|--------|
| FP32 baseline + ablation training | NVIDIA DGX Spark (GB10 Blackwell, 128 GB unified) |
| ONNX export | DGX Spark |
| TRT FP16 / INT8 engine compile | Jetson Orin Nano Super 8GB, JetPack 6.2, TensorRT 10.3.0 |
| Latency benchmarks | Jetson Orin Nano Super 8GB |

## Layout

```
upstream/        Untouched clone of github.com/aliayub7/CBCL-PR for reference
src/             Modern reimplementation
scripts/         Feature extraction, ONNX export, engine build, benchmark drivers
configs/         YAML configs per dataset / per quantization mode
benchmarks/      Latency harness output
results/         CSVs and plots checked into git
tests/           Numerical-equivalence and smoke tests
docs/            AUDIT.md, DATASETS.md, JETSON_TOOLCHAIN.md, RESEARCH_NOTE.md
```

## Headline result (CIFAR-100, ResNet-34 backbone, 5 seeds per precision)

All numbers measured on a Jetson Orin Nano Super 8GB at MAXN_SUPER, JetPack
6.2, TensorRT 10.3.0. Power is full-board VDD_IN sampled at 200 ms cadence
during 15 s of sustained inference. Energy per image is mean board power divided by throughput.

| Precision | Final-increment acc | p95 B=1 | p95 B=64 | Throughput B=64 | Mean board power B=64 | Energy / image B=64 |
|-----------|--------------------:|--------:|---------:|----------------:|----------------------:|--------------------:|
| FP32 (Jetson TRT) | 0.6700 +/- 0.0014 | 2.71 ms | 137.9 ms |   469 img/s | 22.0 W | 46.9 mJ |
| FP16 (Jetson TRT) | 0.6704 +/- 0.0013 | 1.34 ms |  55.3 ms |  1182 img/s | 21.9 W | 18.5 mJ |
| INT8 (Jetson TRT) | 0.6719 +/- 0.0007 | 1.23 ms |  22.8 ms |  2856 img/s | 20.0 W |  7.0 mJ |

Idle baseline: about 6.9 W. FP32 versus INT8 at B=64: 6.1x throughput and 6.7x lower energy per image, with final-increment accuracy of 0.6700 versus 0.6719 (standard deviations 0.0014 and 0.0007 over 5 seeds). All three precisions also agree within seed noise on the per-increment accuracy across all 50 class-incremental updates (`results/cifar100_resnet34_ablation_summary.csv`). On this backbone and dataset, INT8 quantization costs no measurable accuracy.

At B=1 (single-image HRI, where latency dominates): INT8 = 1.23 ms vs FP32 =
2.71 ms (2.2x faster) at 13.4 W vs 20.3 W (6.9 W headroom for other
workloads on a power-constrained robot).

Charts:

- `results/cifar100_resnet34_pareto_b64.png` - latency vs accuracy at batch 64
- `results/cifar100_resnet34_pareto_b1.png` - latency vs accuracy at batch 1
- `results/cifar100_resnet34_forgetting_curves.png` - per-increment accuracy across all 50 increments
- `results/cifar100_resnet34_energy.png` - energy per inference and throughput vs batch size, per precision

`docs/RESEARCH_NOTE.md` is a position paper on latency as a trust channel in human-robot interaction, with a proposed Wizard-of-Oz follow-up. The follow-up has not been run.

## License

[PolyForm Noncommercial 1.0.0](LICENSE). The upstream CBCL-PR code retains its
original MIT license, see `upstream/LICENSE`.

## Citing the original work

```bibtex
@ARTICLE{ayub_tcds_2023,
  author={Ayub, Ali and Wagner, Alan R.},
  journal={IEEE Transactions on Cognitive and Developmental Systems},
  title={CBCL-PR: A Cognitively Inspired Model for Class-Incremental Learning in Robotics},
  year={2023},
  doi={10.1109/TCDS.2023.3299755}
}
```
