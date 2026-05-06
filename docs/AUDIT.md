# CBCL-PR Upstream Audit

Source: `github.com/aliayub7/CBCL-PR` (MIT, last touched ca. 2023, accompanies arXiv:2308.00199 / IEEE TCDS 2023).

This document is the engineering artifact of Phase 1: a per-file dissection of the upstream CBCL-PR reference implementation, used to plan the Jetson port.

## 1. Upstream file map (9 files, ~46 KB Python)

| File | LoC | Role | Heavy compute? |
|------|----:|------|----------------|
| `main_file.py` | 259 | Outer driver loop. Loads pre-extracted features, builds increments, calls clustering, generates pseudo-samples, trains a single Linear classifier per increment. | No (orchestration) |
| `get_features.py` | 77 | One-shot script. Loads CIFAR-100 raw pickle, runs `Img2Vec` over every image, dumps four pickle files (`*_train_features.data`, `*_test_features.data`, `*_train_labels.data`, `*_test_labels.data`). | YES (ResNet-18/34 forward pass over 60k images, runs once offline) |
| `img_to_vec.py` | 132 | `Img2Vec` class. Wraps `torchvision.models.resnet18` / `resnet34` / `alexnet`, registers a forward hook on `avgpool` to grab the 512-dim feature vector. PIL preprocessing pipeline (Resize 256, CenterCrop 224, ImageNet normalize). | YES (the only conv-net component in the whole repo) |
| `my_model.py` | 24 | `Net`. A single `nn.Linear(dim, total_classes)`. The "classifier" is one fully-connected layer over the frozen feature vector. | No (trivial linear) |
| `training_functions.py` | 76 | `train_model`, `eval_model`, `single_batch_train`. Plain SGD loop, no LR schedule, no augmentation. | No (linear classifier on cached features) |
| `get_centroids.py` | 139 | `getCentroids` class. Per-class hierarchical/agglomerative clustering of feature vectors with multiprocessing pool (one process per class). Computes diagonal covariances. | Mid (CPU-bound, sklearn + scipy) |
| `Functions_new.py` | 305 | The clustering primitives (`get_centroids`, `find_distance`, `reduce_centroids`, `predict_multiple`, `get_test_accuracy`). Pure NumPy / SciPy / scikit-learn. Distance metric: Euclidean. Clustering modes: `Agglomerative_variant` (default), `Agglomerative`, `k_means`, `NCM`. | Mid (CPU, pdist on full feature matrix) |
| `get_incremental_data.py` | 83 | `getIncrementalData`. Shuffles class labels by seed, partitions into K-class increments. Pure NumPy. | No |
| `README.md` | 28 | Usage doc. PyTorch 1.3.1, scipy 1.2.1, sklearn 0.21.2 (very old). | n/a |

**Total compute footprint:** essentially one ResNet pass per image at feature-extraction time, then everything downstream is small CPU work on 512-dim vectors and a one-layer linear classifier per increment.

## 2. Architecture in one paragraph

CBCL-PR is **not** an end-to-end trained model. It is a pipeline:

```
  raw image
     v
  ResNet-18 / ResNet-34  (frozen ImageNet weights, no fine-tuning)
     v
  512-dim feature vector
     v
  per-class agglomerative-variant clustering -> centroids + diagonal covariances
     v
  on each new increment:
       sample N synthetic features ~ N(centroid, diag(cov)) for each old centroid
       concat with new-class features
       train a fresh nn.Linear(512, total_classes_so_far) for 25 epochs SGD
     v
  inference: ResNet -> linear -> argmax
```

The "cognitively inspired" bit is the centroid + Gaussian-replay structure (hippocampus -> neocortex consolidation). The classifier itself is trivially one Linear layer.

This matters enormously for the Jetson port: **the only thing worth quantizing is the ResNet feature backbone.** Everything else is either a sub-millisecond linear forward or CPU-side NumPy clustering that does not benefit from TensorRT.

## 3. PyTorch vs Python-prototype split

| Component | Lives in PyTorch graph? | TRT-exportable? | Plan |
|-----------|------------------------:|----------------:|------|
| ResNet-18 backbone (avgpool out, 512-d) | YES | YES | Export to ONNX. Build TRT FP16 + INT8 engines. **Primary deliverable.** |
| ResNet-34 backbone (avgpool out, 512-d) | YES | YES | Same. CIFAR-100 path uses ResNet-34, F-SIOL-310 path uses ResNet-18. |
| `Net` (Linear 512 -> N) | YES | YES (trivial) | Re-train per increment in PyTorch on Spark. On Jetson, fold the matmul into either a small TRT engine or a `torch.nn.Linear` CPU/GPU op (sub-millisecond, not worth a separate engine). |
| `Img2Vec.get_vec` PIL preprocessing | NO (PIL + torchvision transforms, CPU) | NO directly | Reimplement preprocessing in pure NumPy / OpenCV for Jetson, fold ImageNet normalization into the TRT engine input scaling. |
| `getCentroids` + `Functions_new.get_centroids` (Agglomerative_variant) | NO (sklearn + scipy + multiprocessing) | NO | Stay in Python. Single-threaded on Jetson is fine; the clustering is per-class and cheap relative to one ResNet pass. |
| `predict_multiple` / `find_distance` (centroid voting) | NO (NumPy) | NO | Stay in Python. Optional: rewrite as a single `np.linalg.norm` over a stacked centroid matrix to vectorize; current implementation is a Python loop. |
| `train_model` / `single_batch_train` / `eval_model` | YES | NO needed | Stays on Spark for re-training. The Jetson path uses the trained linear weights directly. |
| `getIncrementalData` | NO (NumPy shuffling) | NO | Stays in Python. |

**Net result:** one ONNX file (the backbone) -> two TRT engines (FP16, INT8). Everything else is unchanged Python. This is a clean, narrow porting target.

## 4. Dependency map

Upstream `requirements` (paraphrased from README and source imports):

- `torch==1.3.1` (very old; modern Jetson stack uses torch 2.3+)
- `torchvision` (for `models.resnet18 / resnet34 / alexnet`, ImageNet weights)
- `scipy==1.2.1` (`scipy.cluster.hierarchy`, `scipy.spatial.distance`)
- `scikit-learn==0.21.2` (`sklearn.cluster.KMeans`, `train_test_split`)
- `numpy`, `pandas`, `pickle`, `tqdm`, `cv2`, `Pillow`, `matplotlib`

**Pinned by us (target Jetson env):**
- `torch>=2.3` (JetPack 6.2 ships PyTorch wheels for this)
- `tensorrt==10.3.0` (already on Jetson)
- `onnx>=1.16`, `onnxruntime>=1.18`
- `polygraphy` (TRT INT8 calibration tooling)
- Modern `scipy` and `scikit-learn` (the 1.2.1 / 0.21.2 pins were Python-3.6 era; the algorithms used here are stable across versions).

Note: nothing in the upstream relies on a behavior unique to the old pins. The hierarchical clustering API (`scipy.cluster.hierarchy.fcluster`) and `KMeans` calls are unchanged in modern releases.

## 5. Data assumptions baked into upstream

`main_file.py` defaults assume CIFAR-100:

```python
distance_metric    = 'euclidean'
clustering_type    = 'Agglomerative_variant'
full_classes       = 100
total_classes      = 2          # classes per increment -> 50 increments
k_base = k_limit   = 1
d_best             = 17.0       # Euclidean distance threshold for cluster splits
get_covariances    = True
diag_covariances   = True       # covariance stored as diagonal only (memory)
samples_per        = 40         # pseudo-samples per old class per new increment (few-shot path only)
num_epochs         = 25
batch_size         = 64
```

For F-SIOL-310 the README says:
- swap ResNet-34 -> ResNet-18
- `full_classes = 310`
- the rest of the hyperparameters are dataset-specific and **not pinned in the repo** (we will need to do a small search and document our chosen `d_best`).

This is a known gap. Plan: derive `d_best` empirically by matching the baseline accuracy reported in the TCDS 2023 paper to within 1-2 percentage points, and document our search procedure in `docs/REPRODUCIBILITY.md`.

## 6. Identified bugs / smells in upstream (we will fix in our fork)

1. **`get_features.py:38-39, 50-51`**: writes `img = Image.fromarray(img)` where `img` was never assigned in the loop body (the original `cv2.cvtColor` line is commented out). On Python 3 with a fresh interpreter, `img` will be the loop-iterating variable from a prior scope or NameError. This is dead code in the loop sense; effectively the script processes the *last* image repeatedly. We will rewrite this script cleanly.
2. **`main_file.py:78`** prints the device unconditionally (`print(device)`). Cosmetic; harmless.
3. **`get_centroids.py:73`** unconditionally calls `train_test_split` on `(self.x_train, self.y_train)` to compute a `weighting` that is then thrown away below at lines 92-96 where `total_num` is recomputed. The weighting computation is dead code in the current call path.
4. **`Functions_new.py:31`** `dn = hierarchy.dendrogram(Z)` triggers a matplotlib draw call inside the clustering function. Must be removed or matplotlib backend forced to `Agg` for headless Jetson runs.
5. **`get_centroids.py:102-104`** uses `multiprocessing.Pool(self.total_classes)` with `total_classes=2` per increment. On Jetson Orin Nano (8 GB RAM, 6 ARM cores) this is fine, but we should still respect the global 7-worker cap.
6. **No saved model artifacts.** Upstream re-extracts features every run. We will cache features and centroid state to disk under `results/` to enable <1h reproducibility.
7. **Single-seed reporting.** `main_file.py` runs once with `random.randint(1, 1000)`. We will run multiple seeds and report mean / std.

These will be addressed in our re-implementation; the upstream remains untouched in `upstream/` for reference.

## 7. Datasets

- **CIFAR-100**: trivially available, will be downloaded by torchvision. ~170 MB.
- **F-SIOL-310 (Few-Shot Incremental Object Learning, 310 classes)**: Dr. Ayub's own 2021 dataset, accompanies arXiv:2103.12242. We will need to find the download link from his lab page or paper. If it is not publicly hosted, we fall back to **Caltech-101** (which the upstream README also supports) and document the substitution. F-SIOL-310 is preferred because it is the dataset most relevant to his current robotics work and reusing it shows we read his earlier papers carefully.
- **Calibration set for TRT INT8**: 500-1000 images held out from the train split, never used for clustering or classifier training. Standard entropy calibration via `polygraphy`.

## 8. Reproduction targets (numerical)

From the TCDS 2023 paper we expect roughly (need to confirm exact tables):

- **CIFAR-100**, ResNet-34 features, 50 increments of 2 classes: final-increment accuracy in the 50-55% range, monotonically decreasing curve from a single-task accuracy of ~70%.
- **F-SIOL-310**, ResNet-18 features: lower absolute accuracy, similar shape.

Our FP32 reproduction must land within ~2 percentage points of the published curve at every checkpoint (fail criterion: cannot trust any quantization delta otherwise).

## 9. TRT export plan

```
torchvision.models.resnet18(weights=DEFAULT)          # avgpool output, 512-d
   -> strip final fc layer
   -> torch.onnx.export(opset=17, dynamic_axes={'input': {0: 'batch'}})
   -> trtexec --onnx=... --fp16 --saveEngine=resnet18_fp16.engine
   -> trtexec --onnx=... --int8 --calib=... --saveEngine=resnet18_int8.engine
```

Same for ResNet-34. ImageNet normalization will be folded into the engine via a leading scale/bias node so the runtime sees raw uint8 -> float input.

## 10. What ships out of Phase 1

- `upstream/` (untouched reference clone)
- `docs/AUDIT.md` (this file)
- `LICENSE` (PolyForm Noncommercial 1.0.0, matching deimos-autonomy and other Pylox repos)
- `README.md` (project overview, kept short until Phase 5 results land)
- `requirements.txt` (modern pinned deps for Spark side and Jetson side)
- `.gitignore` (caches, engines, dataset blobs)
- `src/`, `scripts/`, `benchmarks/`, `configs/`, `calibration/`, `tests/`, `results/` (empty stubs ready for Phase 2 onward)

## 11. Open questions tracked for later phases

- Can we obtain F-SIOL-310 directly? (Phase 2 blocker; fallback Caltech-101.)
- Exact TCDS 2023 numerical baselines for accuracy curves? (Need to pull arXiv:2308.00199 PDF and extract tables for our `docs/REPRODUCIBILITY.md`.)
- Does the linear classifier benefit from TRT at all, or is `torch.nn.Linear(512, N)` already at the noise floor? (Phase 5 measurement question.)
- INT8 calibration set composition: random vs class-balanced? (Phase 3.)
