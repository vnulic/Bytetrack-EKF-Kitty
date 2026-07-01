# ByteTrack + CTRV Extended Kalman Filter on KITTI

Vehicle multi-object tracking that augments **ByteTrack** with a **CTRV (Constant
Turn-Rate and Velocity) Extended Kalman Filter** in place of the original linear
constant-velocity Kalman filter, evaluated on **KITTI 2D-box** tracking.

The CTRV EKF is wired into the unmodified ByteTrack via runtime injection (no edits to
`byte_tracker.py` / `matching.py` / `basetrack.py`). State layout is box-first
`[cx, cy, a, h, v, θ, ω, va, vh]`, preserving ByteTrack's `mean[:4] = [cx,cy,a,h]`
invariant. See `ByteTrack/yolox/tracker/ekf.py`.

## Milestone 2.3 — parameter tuning (headline result)

Official KITTI TrackEval (car class), sequences 0000–0004:

| Config | HOTA | MOTA | IDF1 | AssA | ID-sw | FP | FN | End-to-end FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ByteTrack + KF (baseline) | 40.80 | **40.62** | 56.90 | 49.95 | 27 | 312 | 2386 | 20.32 |
| ByteTrack + CTRV (tuned)  | **42.55** | 39.99 | **60.12** | **53.78** | **24** | 344 | 2386 | 20.18 |

**Tuned parameter:** `init_std_omega = 0.01` (cold-start yaw-rate covariance; was 1.0).
All other filter constants stay at their defaults — the sweep found no reproducible gain
from moving them. CTRV's benefit concentrates on turn-heavy scenes (seq 0004: IDF1 +23,
AssA +23) at a small coasting-FP cost on short/static scenes. Full analysis in
[docs/M2.3_Results.md](docs/M2.3_Results.md).

## Documentation

- [docs/M2.3_Parameter_Tuning.md](docs/M2.3_Parameter_Tuning.md) — the six tunable
  parameters, their theoretical effect (prediction / covariance / innovation / ID-switches
  / recovery), and the search space.
- [docs/M2.3_Results.md](docs/M2.3_Results.md) — sweep results, benchmark, qualitative
  failure analysis, recommendation.
- `docs/` also contains the earlier EKF design, integration, and KITTI trajectory analyses.

## Reproduce

```bash
# 1. cache YOLOX detections once per sequence (GPU)
python tuning/cache_detections.py --seqs 0000 0001 0002 0003 0004
# 2. run the parameter sweep -> output/tuning/results.csv, best_config.json
python tuning/grid_search.py
# 3. final KF vs CTRV benchmark -> output/tuning/benchmark.json
python tuning/phase3_benchmark.py
# (optional) side-by-side comparison videos
python tuning/render_compare.py --seqs 0004 0000
```

The tuning harness (`tuning/`) caches detections so every configuration is a fast,
deterministic tracker pass over identical detections; results are bit-reproducible.

## Not included in this repo (download separately)

- `datasets/KITTI/...` — KITTI tracking images + `label_02` labels (~15 GB).
- `weights/yolox_s.pth` — YOLOX-S COCO weights (~69 MB).
- `*.mp4` rendered videos and `output/det_cache/` (regenerable).

## Third-party

- `ByteTrack/` — ByteTrack (YOLOX detector + tracker), with `yolox/tracker/ekf.py` added.
- `TrackEval/` — official HOTA/CLEAR/Identity evaluator (used for KITTI 2D-box metrics).
