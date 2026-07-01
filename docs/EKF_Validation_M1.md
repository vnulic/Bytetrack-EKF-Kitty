# Milestone 1 — Full-KITTI EKF Identity Validation

> Goal: prove the interface-compatible 8-state `ExtendedKalmanFilter` is a bit-exact
> drop-in for the linear `KalmanFilter` on a real sequence, end-to-end.
> Sequence: KITTI training **0001** (447 frames) — the same sequence as the Phase-3
> baseline. No CTRV. No ByteTrack source modified.

## Method

- **Detector run once, detections cached.** YOLOX-S inference + vehicle-class filter is
  executed a single time; the per-frame detections are cached and replayed to **both**
  tracker passes. This removes GPU detector non-determinism, so any output difference is
  attributable to the **filter alone**.
- **Runtime injection** (no source edit): before constructing `BYTETracker`, rebind
  `byte_tracker.KalmanFilter` and `STrack.shared_kalman` to the chosen filter class.
- **Constant FPS overlay** (`fps=0.0`) in `plot_tracking` for both passes, so the video
  is not confounded by run-to-run timing text.
- Two passes: **KF** → `output/kitti_0001_kf.{txt,mp4}`; **EKF** → `output/kitti_0001_ekf.{txt,mp4}`.

## Results

| Check | KF | EKF | Verdict |
|---|---|---|---|
| Frames processed | 447 | 447 | ✅ equal |
| Track entries (MOT rows) | 1842 | 1842 | ✅ equal |
| Unique track IDs | 89 | 89 | ✅ equal |
| `(frame, id)` key sets | — | — | ✅ **identical** |

**Max absolute difference per state variable (EKF vs KF):**

| x | y | w | h | score |
|---|---|---|---|---|
| 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |

- **MOT result file:** **byte-identical** — both files md5 `0c0a9d24…`.
- **Cross-check vs canonical Phase-3 baseline** (`output/kitti_0001.txt`): 1842 entries,
  key set symmetric-difference 0, max|Δ| = 0.00 → the EKF also reproduces the original
  baseline exactly (the detector was deterministic across runs here).
- **Output video:** 447 frames decoded, **max pixel difference = 0 (pixel-identical)**;
  with the constant overlay the mp4s are in fact **byte-identical** (both 36,348,732 B,
  equal md5). *Caveat:* this byte-identity holds because the overlay text was fixed; in
  the normal pipeline the live "fps: …" overlay differs run-to-run, so the videos would
  then differ **only** in that small text region (tracking pixels still identical).

## Runtime / overhead

| Metric | KF | EKF | Δ |
|---|---|---|---|
| Detector time (shared, run once) | 19.56 s | — | — |
| Tracker-only time (447 frames) | 505.8 ms | 593.4 ms | **+87.6 ms (+17.3 %)** |
| Tracker-only equiv. FPS | 884 | 753 | — |
| Per-frame tracker cost | 1.13 ms | 1.33 ms | +0.20 ms |
| **End-to-end FPS** (detector + tracker) | **22.27** | **22.18** | **−0.43 %** |

The EKF wrapper adds ~17 % to the *tracker* cost (extra `f`/`h`/Jacobian indirection and
a `multi_dot` in predict), but the tracker is ~1 ms/frame versus ~44 ms/frame for the
detector, so the **end-to-end penalty is ~0.4 % (≈0.1 FPS)** — negligible on the GTX 1650.

## Conclusion

The 8-state `ExtendedKalmanFilter` is a **numerically exact, drop-in replacement** for
`KalmanFilter`: identical frames, tracks, IDs, boxes, scores; byte-identical MOT file;
pixel-identical video; ~0.4 % end-to-end runtime cost. The EKF scaffolding (state-
transition / observation functions + Jacobians) is therefore validated end-to-end and
ready for the CTRV motion model in Milestone 2.

*Artifacts:* `output/kitti_0001_{kf,ekf}.{txt,mp4}`; validator
`scratchpad/validate_ekf_kitti.py`.
