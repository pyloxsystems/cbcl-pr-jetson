# Datasets used in CBCL-PR-Jetson

## CIFAR-100

- Source: `torchvision.datasets.CIFAR100(download=True)`
- Size: 60,000 32x32 RGB images, 100 classes (500 train + 100 test per class)
- License: MIT-style, free for research
- Status: **acquired** at `data/cifar-100-python/` (170 MB)

## F-SIOL-310 (Few-Shot Incremental Object Learning, 310 classes)

- Original paper: Ayub & Wagner, *F-SIOL-310: A Robotic Dataset and Benchmark for Few-Shot Incremental Object Learning*, arXiv:2103.12242 (2021).
- Captured on a Fetch mobile manipulator. 310 household-object classes.
- License: not stated by authors in any public source we found.
- Status: **download pending operator approval**.

### Download path

Found via [tyler-hayes/Embedded-CL](https://github.com/tyler-hayes/Embedded-CL)'s README, which references it for benchmarking. The CBCL-PR repo itself does not publish a link.

```
https://drive.google.com/file/d/1nYAJt5eiJy6jc5DvqbIkzu_oFoJCUyjW/view
```

To download:

```bash
mkdir -p data/fsiol310 && cd data/fsiol310
python3 -m gdown --fuzzy "https://drive.google.com/file/d/1nYAJt5eiJy6jc5DvqbIkzu_oFoJCUyjW/view" -O FSIOL-310.zip
unzip FSIOL-310.zip
```

Approximate size: comparable to Caltech-101 (~1-3 GB, unconfirmed until download).

## Caltech-101 (fallback)

- Source: `torchvision.datasets.Caltech101(download=True)` (or manual from the Caltech mirror)
- Size: ~9,000 images, 101 classes
- License: free for research
- Use: substitute for F-SIOL-310 in the ablation if F-SIOL-310 cannot be obtained, with the substitution clearly documented in the research note.

## INT8 calibration set

- 500 images sampled class-balanced from CIFAR-100 train. See `scripts/build_int8_calibration.py`.
