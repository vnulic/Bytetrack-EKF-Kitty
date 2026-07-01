# ByteTrack — Repository Structure

> Read-only analysis of the official repository cloned from
> `https://github.com/ifzhang/ByteTrack.git` (Yifu Zhang / Megvii — **not a fork**).
> Local path: `ByteTrack/` (sibling of this `docs/` folder).
> Nothing in the repository has been modified.

---

## 1. Top-level layout

```
ByteTrack/
├── assets/          # README/paper media (GIFs, PNGs) — no code
├── datasets/        # dataset mount-point + training image path lists
├── deploy/          # production inference backends (TensorRT/ONNX/ncnn/DeepStream)
├── exps/            # YOLOX *detector* experiment/config files
├── tools/           # runnable entry-point scripts (train / track / demo / export)
├── tutorials/       # recipes to graft BYTE onto other trackers (3rd-party)
├── videos/          # sample demo clip (palace.mp4)
├── yolox/           # THE Python package: detector + tracker + data + eval
├── Dockerfile
├── LICENSE
├── README.md
├── requirements.txt
├── setup.cfg        # isort/flake8 config only
└── setup.py         # builds the yolox._C C++ extension; installs the package
```

| Directory | Code? | Role in the detect→track pipeline | Relevant to the future EKF? |
|---|---|---|---|
| `yolox/` | ✅ Python pkg | **Everything**: detector, tracker, data, evaluators | ⭐ **Primary** — the KF lives here |
| `tools/` | ✅ scripts | Executable glue (train/track/demo/export) | Indirect — demo & eval harness |
| `exps/` | ✅ configs | YOLOX **detector** configs | Low |
| `datasets/` | ⬚ data | Where MOT/KITTI data is placed | Low (provides measurements) |
| `deploy/` | ✅ C++/py | Production ports of detector+tracker | Secondary (3 duplicate KFs) |
| `tutorials/` | ✅ 3rd-party | BYTE-on-other-frameworks recipes | Reference only |
| `assets/` | ⬚ media | README figures/GIFs | None |
| `videos/` | ⬚ media | `palace.mp4` demo input | None (test input) |

Legend: ⬚ = no algorithmic code.

---

## 2. `yolox/` — the core package

The single importable package. All `tools/` scripts and the ONNX deploy demo
import from here. Twelve submodules:

| Submodule | Purpose | Pipeline stage |
|---|---|---|
| **`tracker/`** | ⭐ **ByteTrack itself**: `BYTETracker`, `STrack`, `BaseTrack`, linear `KalmanFilter`, `matching` | Association + state estimation |
| `models/` | YOLOX detector (backbone `darknet`/`yolo_pafpn`, `yolo_head`, `losses`, `network_blocks`, `YOLOX`) | Detection |
| `data/` | Datasets (`datasets/mot.py`, COCO wrappers), data augmentation, dataloaders, prefetcher, samplers | Input / training |
| `evaluators/` | `MOTEvaluator`, `COCOEvaluator`, CLEAR-MOT `evaluation.py` | Evaluation |
| `exp/` | `Exp` base class + builder (`get_exp`) that wires model + data + hyperparams | Config |
| `core/` | `Trainer` and distributed `launch` | Training |
| `utils/` | Boxes/NMS, visualization (`plot_tracking`), logger, checkpoint, EMA, metrics, model info | Cross-cutting |
| `layers/` | C++ extension glue (`csrc/`) + `fast_coco_eval_api` | Detector / eval |
| `tracking_utils/` | `timer`, `io`, MOT `evaluation` helpers | Eval / timing |
| `sort_tracker/` | **SORT baseline** (uses `filterpy`) — *not* ByteTrack | Comparison only |
| `deepsort_tracker/` | **DeepSORT baseline** (ReID + KF) — *not* ByteTrack | Comparison only |
| `motdt_tracker/` | **MOTDT baseline** (ReID via `h5py`) — *not* ByteTrack | Comparison only |

> **Key distinction:** Only `yolox/tracker/` is the ByteTrack algorithm. The three
> `*_tracker/` siblings are **baseline trackers** kept for comparison in the paper.
> They are the reason `filterpy`, `h5py`, and `scikit-image` appear in
> `requirements.txt` even though ByteTrack itself never imports them.

### `yolox/tracker/` contents (the focus of all later EKF work)

| File | Bytes | Contains |
|---|---|---|
| `byte_tracker.py` | 12 270 | `STrack` (tracklet) + `BYTETracker` (the algorithm) + pool helpers |
| `kalman_filter.py` | 9 816 | `KalmanFilter` — **linear, constant-velocity** filter (8-D state) |
| `matching.py` | 6 380 | IoU/embedding cost, gating, `linear_assignment` (LAP-JV), score fusion |
| `basetrack.py` | 1 003 | `TrackState` enum + `BaseTrack` base class + global id counter |

> Note: there is **no `__init__.py`** in `tracker/`; the package resolves via
> `find_namespace_packages()` in `setup.py`.

---

## 3. `tools/` — entry-point scripts (no algorithmic logic)

| Script | What it does |
|---|---|
| `demo_track.py` | Standalone inference on image/video/webcam. Defines `Predictor`, **instantiates `BYTETracker` directly**, visualizes with `plot_tracking`. *Best harness to exercise an EKF on real input.* |
| `track.py` | Main ByteTrack **evaluation** entry. Runs detector→`BYTETracker` via `MOTEvaluator`, writes MOTChallenge txt, scores with `motmetrics`. Exposes `track_thresh`, `track_buffer`, `match_thresh`, `mot20`. |
| `mota.py` | MOTA-focused variant of `track.py`. |
| `track_sort.py` / `track_deepsort.py` / `track_motdt.py` | Same harness for the SORT / DeepSORT / MOTDT **baselines**. |
| `train.py` | Trains the YOLOX **detector** (`Trainer` + `launch`). |
| `convert_*_to_coco.py` | Convert MOT17/MOT20/CrowdHuman/CityPersons/ETHZ annotations → COCO. |
| `mix_data_*.py` | Merge datasets into mixed training sets. |
| `interpolation.py` | Offline **DTI** (linear gap-filling of finished tracklets), then re-score. A separate offline smoother — *not* the online filter. |
| `export_onnx.py` / `trt.py` | Export detector to ONNX / TensorRT. |
| `convert_video.py` / `txt2video.py` | Video codec normalization / render results back onto frames. |

---

## 4. `exps/` — detector configurations

```
exps/
├── default/          # generic YOLOX sizes: nano, tiny, s, m, l, x, yolov3
└── example/mot/       # MOT-specific detector training configs
    ├── yolox_x_mix_det.py        # main MOT17 detector
    ├── yolox_x_ablation.py
    ├── yolox_x_mot17_half.py
    ├── yolox_x_mix_mot20_ch.py
    └── yolox_{s,m,l,tiny,nano}_mix_det.py
```

Each file subclasses `yolox.exp.Exp` and sets model size, data paths, and
training hyper-parameters. These configure the **detector**, not the tracker.
For KITTI work, a new `Exp` here would point the detector at KITTI-as-COCO data.

---

## 5. `datasets/` — data mount point

```
datasets/
└── data_path/
    ├── citypersons.train     # newline-separated image paths (CityPersons)
    └── eth.train             # newline-separated image paths (ETHZ)
```

The directory is otherwise **empty by design**: per the README, users place or
symlink the actual datasets (MOT17, MOT20, CrowdHuman, and — for this project —
**KITTI**) under here. The `.train` files are path manifests used when building
mixed detector-training sets. No tracker code reads this directory at runtime; it
only feeds the detector/dataloader.

---

## 6. `deploy/` — production inference backends

Standalone re-implementations of detector + tracker for four runtimes:

| Backend | Lang | Notes |
|---|---|---|
| `TensorRT/cpp` | C++ | Self-contained port: `BYTETracker`, `STrack`, `kalmanFilter`, `lapjv` (Eigen). ~200 FPS. |
| `TensorRT/python` | doc | Points back to `tools/` for export/inference. |
| `ONNXRuntime` | Python | **Reuses the `yolox` package** + Python `BYTETracker`. ~16 FPS CPU. |
| `ncnn/cpp` | C++ | Edge/mobile mirror of the TensorRT C++ port. ~5 FPS. |
| `DeepStream` | C++ | Builds `libByteTracker.so` as an NvMOT plugin. |

> ⚠️ The **linear** Kalman filter is duplicated in **three** C++ files
> (`TensorRT/cpp/src/kalmanFilter.cpp`, `ncnn/cpp/src/kalmanFilter.cpp`,
> `DeepStream/src/KalmanFilter.cpp`). If an EKF must reach production, each would
> need porting; the surrounding `BYTETracker`/`lapjv` code is unaffected.

---

## 7. `tutorials/` — third-party integration recipes

Per-method folders (`centertrack`, `cstrack`, `ctracker`, `fairmot`, `jde`,
`motr`, `qdtrack`, `trades`, `transtrack`) that show how to drop BYTE association
onto another framework. Each has a `README.md`, a `byte_tracker.py` adapted to
that framework, and usually a `mot_online/` package with its own (again **linear**)
`kalman_filter.py`, `matching.py`, `basetrack.py`.

These are **decoupled duplicates** — not imported by the core package. For EKF
work they are useful only as confirmation that **no nonlinear/EKF motion model
exists anywhere in the repo today**, and as examples of the `KalmanFilter` API
contract (`initiate/predict/update/multi_predict/gating_distance`) an EKF must preserve.

---

## 8. Where the EKF will eventually go

```
PRIMARY  →  yolox/tracker/kalman_filter.py   (replace/extend predict & update)
            yolox/tracker/byte_tracker.py    (STrack.predict / multi_predict / update call sites)
EXERCISE →  tools/demo_track.py              (visual check on video)
EVALUATE →  tools/track.py + motmetrics      (MOTA/IDF1 vs. linear-KF baseline)
SECONDARY → deploy/*/kalmanFilter.cpp        (only if shipped to production)
```

See `Architecture.md` for the data-flow and `Tracker_DeepDive.md` for the
module-level reverse engineering.
