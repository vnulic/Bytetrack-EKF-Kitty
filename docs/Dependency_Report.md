# ByteTrack — Dependency Report

> Sources inspected (read-only): `ByteTrack/requirements.txt`, `ByteTrack/setup.py`,
> `ByteTrack/setup.cfg`, the README install steps, and actual `import` statements
> across `yolox/` and `tools/`.
> **No packages have been installed as a result of this report.** Installation
> waits for your approval (Phase-2 Step 4).

---

## 1. Key facts up front

- **No `pyproject.toml`** exists in the repository. Packaging is via `setup.py`
  (which compiles the `yolox._C` C++ extension and calls
  `find_namespace_packages()`).
- `requirements.txt` is **not authoritative**: it both *omits* packages the core
  tracker actually imports (`cython_bbox`, `pycocotools`) and *lists* packages only
  used by the **baseline** trackers (`filterpy`, `h5py`) or not imported at all
  (`scikit-image`).
- Classification used below:
  - **mandatory** = needed just to `import` the core `BYTETracker`
    (`yolox/tracker/*`) and run `tools/demo_track.py` inference.
  - **conditional** = needed only for a specific stage (training, MOT-metric
    evaluation, ONNX/TensorRT export, dataset conversion).
  - **optional** = used only by non-ByteTrack baselines or tutorials, or unused.

---

## 2. Full dependency classification

| Package | Declared in | Status | Why it's needed | Imported by | Useful for EKF later? |
|---|---|---|---|---|---|
| **numpy** | requirements | **mandatory** | All array/state/bbox math | tracker/*, almost everything | ⭐ Yes — state mean, covariance, Jacobians |
| **scipy** | import-only* | **mandatory** | `scipy.linalg` Cholesky in the KF; `cdist` in matching | `kalman_filter.py`, `matching.py` | ⭐ Yes — same linalg used by an EKF |
| **torch** (≥1.7) | requirements + setup.py | **mandatory** | Detector + tensor ops; `byte_tracker.py` uses `torch.nn.functional` | tracker, models, utils, setup.py | Indirect (detector feeds measurements) |
| **torchvision** (≥0.10) | requirements | **mandatory** | NMS/ops; pulled eagerly via `yolox.utils.boxes` | `utils/boxes.py` (eager) | Indirect (detector/NMS) |
| **opencv-python** (`cv2`) | requirements | **mandatory** | Image/video I/O + drawing; also imported by `matching.py` | `demo_track.py`, `visualize.py`, `matching.py` | Indirect (visualize predicted vs corrected) |
| **lap** | requirements | **mandatory** | Jonker–Volgenant linear-assignment solver — the association core | `matching.py` (`linear_assignment`) | ⭐ Yes — EKF still needs LAP association |
| **cython_bbox** | README step only | **mandatory** | Fast IoU (`bbox_overlaps`) on the association path | `matching.py` | Yes — IoU matching unchanged by EKF |
| **loguru** | requirements | **mandatory** | Logging used by demo and most modules (eager via `yolox.utils`) | `utils/logger.py`, demo, core, evaluators | Marginal |
| **thop** | requirements | **mandatory**† | `profile()` for model info — **imported eagerly** by `yolox.utils.model_utils` | `utils/model_utils.py` | No |
| **tabulate** | requirements | **mandatory**† | Prints the `Exp` config table — **imported eagerly** by `yolox.exp.base_exp` | `exp/base_exp.py` | No |
| **tqdm** | requirements | conditional | Progress bars in evaluators | `evaluators/*` | No |
| **pycocotools** | README step only | conditional | COCO/MOT annotation loading + detection eval | `data/datasets/mot.py`, `evaluators/*`, `layers/fast_coco_eval_api.py` | Eval/data only |
| **cython** | README step | conditional | Build prereq for `pycocotools` + `cython_bbox` | (build time) | No |
| **motmetrics** | requirements | conditional | CLEAR-MOT metrics (MOTA/IDF1) | `evaluators/evaluation.py`, `tracking_utils/evaluation.py`, `tools/track*.py` | ⭐ Yes — to benchmark EKF vs baseline |
| **pandas** | import-only* | conditional | Formats MOT metric tables (via motmetrics) | `evaluators/evaluation.py` | Marginal (results tables) |
| **tensorboard** | requirements | conditional | `SummaryWriter` during training | `core/trainer.py` | Marginal |
| **onnx** (==1.8.1) | requirements | conditional | ONNX export graph | `tools/export_onnx.py` | No |
| **onnx-simplifier** (==0.3.5) | requirements | conditional | Simplify exported ONNX | `tools/export_onnx.py` | No |
| **onnxruntime** (==1.8.0) | requirements | conditional | Run exported ONNX | `deploy/ONNXRuntime/*` | No |
| **torch2trt** | import-only | conditional | torch→TensorRT (lazy, `--trt`) | `tools/trt.py`, lazy in evaluators/demo | No |
| **tensorrt** | import-only | conditional | TensorRT engine build | `tools/trt.py` | No |
| **filterpy** | requirements | **optional** | `filterpy.kalman.KalmanFilter` — **SORT baseline only** | `sort_tracker/sort.py` | ⭐⭐ Ships `ExtendedKalmanFilter` — directly useful **if** we later adopt it |
| **h5py** | requirements | **optional** | HDF5 ReID weights — **MOTDT baseline only** | `motdt_tracker/reid_model.py` | No |
| **scikit-image** | requirements | **optional** | Listed but **no import** found in `yolox/` or `tools/` (only `tutorials/`) | — | No |

\* `scipy`/`pandas` are not pinned in `requirements.txt` but are imported directly
on the (core / eval) code paths, so they must be present.
† `thop` and `tabulate` look optional but are **eager imports** reached through
`from yolox.utils import ...` and `from yolox.exp import get_exp` in
`demo_track.py` — so the package fails to import without them, even for pure inference.

---

## 3. Already-installed vs. missing (vs. current `bytetrack-ekf` env)

**Current env** (`environment.yml`): Python 3.10.20, `torch 2.6.0+cu124`,
`torchvision 0.21.0+cu124`, `numpy 2.2.6`, `pillow 12.2.0`, plus torch's own deps
(`filelock`, `fsspec`, `jinja2`, `markupsafe`, `mpmath`, `networkx`, `sympy`,
`typing-extensions`).

### ✅ Already installed (satisfy ByteTrack)
- `numpy`, `torch`, `torchvision`, `Pillow`

### ❌ Missing — MANDATORY to import & run the core tracker / demo
| Package | pip name |
|---|---|
| OpenCV | `opencv-python` |
| SciPy | `scipy` |
| LAP solver | `lap` |
| Fast IoU | `cython_bbox` (needs `cython` + a C/C++ compiler) |
| Logging | `loguru` |
| Model FLOPs (eager) | `thop` |
| Config table (eager) | `tabulate` |

### ◐ Missing — CONDITIONAL (install only when that stage is needed)
- Evaluation: `tqdm`, `motmetrics`, `pycocotools` (+ `cython`), `pandas`
- Training: `tensorboard`
- Export/deploy: `onnx`, `onnx-simplifier`, `onnxruntime`, `torch2trt`, `tensorrt`

### ⊘ Intentionally NOT installing (per your instruction)
- `filterpy` — SORT baseline only. *(Will revisit when we design the EKF — its
  `ExtendedKalmanFilter` may be useful then.)*
- `h5py` — MOTDT baseline only.
- `scikit-image` — not imported by ByteTrack.

---

## 4. ⚠️ Compatibility risks to resolve before the "run" phase

These are **flagged, not fixed** (no code changes, no installs yet):

1. **`np.float` removed in NumPy ≥1.24 — current env has NumPy 2.2.6.**
   The original code calls the removed alias `np.float` in
   `yolox/tracker/matching.py` (lines ~61, 66, 67) and
   `yolox/tracker/byte_tracker.py` (line 18), among others. On NumPy 2.x these
   raise `AttributeError: module 'numpy' has no attribute 'float'`, so the
   **unmodified** tracker will crash at runtime.
   → *Options (decide later):* pin `numpy<1.24` in the env, **or** (forbidden now)
   edit the code. Since the rule is "do not modify ByteTrack," the clean path is a
   NumPy downgrade in the env. Needs your approval.

2. **`cython_bbox` build.** Compiles against NumPy headers and needs a C/C++
   compiler (MSVC Build Tools on Windows). It also predates NumPy 2.x; pairing it
   with a pinned `numpy<1.24` avoids ABI surprises.

3. **`lap` build on Windows.** `lap` is a C-extension; a prebuilt wheel for
   cp310/win_amd64 usually exists, but a compiler may be required as fallback.

4. **`onnx==1.8.1` / `onnxruntime==1.8.0` pins are old** and likely have no
   cp310 wheels — only relevant if/when we do ONNX export (skip for now).

> Net effect: a truly runnable baseline likely needs `numpy<1.24`. That conflicts
> with the NumPy 2.2.6 that `torch 2.6.0` pulled in (torch 2.6 *allows* but does not
> *require* NumPy 2.x — it also works with `numpy>=1.23,<2`). Resolving this is the
> first task of the run phase, on your go-ahead.

---

## 5. `environment.yml` caveat (already noted)

The exported `environment.yml` captured `torch==2.6.0+cu124` / `torchvision==0.21.0+cu124`
but **not** the `--index-url https://download.pytorch.org/whl/cu124`. Re-creating
the env from that file with a plain resolver would fail to find those `+cu124`
builds on PyPI. When we finalize the env, the file needs either a `--extra-index-url`
pip line or a documented manual torch-install step.

---

## 6. Recommended minimal install (for your approval — NOT executed)

To get a **clean, importable baseline tracker + demo** and nothing more:

```
# core tracker + demo (mandatory), pip into the bytetrack-ekf env
opencv-python  scipy  lap  cython  cython_bbox  loguru  thop  tabulate
```

Add later, per stage, only when needed:
```
# evaluation (KITTI MOTA/IDF1):  tqdm  pycocotools  motmetrics  pandas
# training:                      tensorboard
```

And — pending your decision in §4 — likely `numpy<1.24` to make the unmodified
original code run.
