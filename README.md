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

Phase 1 complete: upstream audit and project scaffolding (see
[`docs/AUDIT.md`](docs/AUDIT.md)).

Phases 2 through 7 in progress.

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
calibration/     INT8 calibration data and scripts
benchmarks/      Latency harness output
results/         CSVs and plots checked into git
tests/           Numerical-equivalence and smoke tests
docs/            AUDIT.md, REPRODUCIBILITY.md, RESEARCH_NOTE.md
```

## Reproducibility

Target: a graduate student with one Jetson Orin Nano can reproduce all benchmark
numbers in under one hour. See `docs/REPRODUCIBILITY.md` (added in Phase 5).

## Headline result (CIFAR-100, ResNet-34 backbone, 5 seeds per precision)

| Precision | Final-increment acc | Backbone p95 (B=1) | Backbone p95 (B=64) |
|-----------|--------------------:|-------------------:|--------------------:|
| FP32 (Spark accuracy reference) | 0.6700 +/- 0.0014 | Jetson FP32 engine compile pending | Jetson FP32 engine compile pending |
| FP16 (Jetson TRT 10.3) | 0.6704 +/- 0.0013 | 1.343 ms | 55.30 ms |
| INT8 (Jetson TRT 10.3) | 0.6719 +/- 0.0007 | 1.227 ms | 22.82 ms |

All three precisions agree within statistical noise on both final-increment
accuracy AND the full per-increment forgetting trajectory across all 50
class-incremental updates. INT8 quantization on a prototype-based CL backbone
is therefore a free deployment win: ~2.4x throughput on Jetson Orin Nano with
no measurable accuracy or forgetting-dynamics degradation.

Charts:

- `results/cifar100_resnet34_pareto_b64.png` - latency vs accuracy at batch 64
- `results/cifar100_resnet34_pareto_b1.png` - latency vs accuracy at batch 1
- `results/cifar100_resnet34_forgetting_curves.png` - per-increment accuracy across all 50 increments

See `docs/RESEARCH_NOTE.md` for the full position paper and the proposed
Wizard-of-Oz follow-up tying this to perceived-competence latency thresholds
in human-robot interaction.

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
