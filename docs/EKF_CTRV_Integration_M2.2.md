# Milestone 2.2 — CTRV Integration into ByteTrack (deliverables)

> Goal: run the CTRV EKF end-to-end inside ByteTrack on one KITTI sequence via runtime
> injection, and confirm a **stable** run. No parameter tuning, no KF benchmark.
> No ByteTrack source modified.

## 1. Integration report

**Approach:** runtime injection (validated in M1) — three minimum migration changes,
all applied at runtime, zero edits to `byte_tracker.py` / `matching.py` / `basetrack.py`:

| # | Migration | How |
|---|---|---|
| 1 | tracker kalman injection | `byte_tracker.KalmanFilter = CTRVExtendedKalmanFilter` (so `BYTETracker.__init__` builds the CTRV filter) |
| 2 | shared_kalman injection | `STrack.shared_kalman = CTRVExtendedKalmanFilter()` |
| 3 | lost-track freeze index (vh only) | monkey-patched `STrack.multi_predict` / `STrack.predict` to zero **index 8 (vh)** instead of 7, for non-`Tracked` tracks |

Layout B `[cx, cy, a, h, v, θ, ω, va, vh]` used exactly; `mean[:4] = [cx,cy,a,h]`
preserved, so `tlwh`/`tlbr`/`H` need no change (per the migration checklist). Runner:
`scratchpad/run_ctrv_kitti.py`. Sequence: KITTI **0001** (447 frames). Visual check of
frames 101/301 shows tight, correctly-placed vehicle boxes.

**Validation results (all objectives met):**

| Objective | Result |
|---|---|
| No runtime exceptions | ✅ **NONE** (447/447 frames completed) |
| Covariance finite | ✅ no NaN/Inf anywhere (`n_nonfinite = 0`) |
| No NaN / Inf | ✅ 0 |
| Track IDs stable | ✅ 92 unique IDs, max 10 concurrent, 1838 track rows |
| Bounding boxes reasonable | ✅ 0 unreasonable boxes; `min h = 17.5 px > 0`; visually correct |
| No exploding state | ✅ `max|state| = 2451.9` (< 1e4 threshold) |

**VERDICT: STABLE RUN.**

## 2. Runtime log

Full log: `output/kitti_0001_ctrv_log.txt`. Per-checkpoint trace:

```
frame    1/447  tracks= 4  max|state|=1007.1  maxTr(P)=1.3e+03  min_h=50.0  max|v|=0.0   max|w|=0.000
frame   50/447  tracks= 4  max|state|=2174.1  maxTr(P)=2.8e+07  min_h=23.4  max|v|=59.5  max|w|=0.623
frame  100/447  tracks= 5  max|state|=2174.1  maxTr(P)=4.0e+07  min_h=23.1  max|v|=62.2  max|w|=5.556
frame  300/447  tracks= 6  max|state|=2451.9  maxTr(P)=1.3e+08  min_h=21.2  max|v|=77.6  max|w|=5.796
frame  447/447  ...        max|state|=2451.9  maxTr(P)=1.3e+08  min_h=17.5  max|v|=77.6  max|w|=5.796
```

Summary: 447/447 frames, tracker time **1471 ms** (~3.3 ms/frame; vs ~1.1 ms/frame for the
linear KF — the loop-form `multi_predict` + trig, still ≪ ~44 ms/frame detector). Outputs:
`output/kitti_0001_ctrv.{txt,mp4}`.

## 3. First failure

**None.** No exception, no non-finite state, no degenerate box across the whole sequence.

## 4. Remaining issues (bounded — none destabilising; tuning deferred per instructions)

1. **Unphysical yaw-rate estimates.** `max|ω| = 5.80 rad/frame` (≈ 332°/frame) on some
   tracks — vs the real KITTI scale of ~0.05 rad/frame. The untuned filter overfits noise
   into `ω` for short/erratic tracks (exactly the open-loop fragility the motion-model
   bake-off predicted). Bounded (cos/sin keep `f` finite), but it degrades motion quality.
   → fix later by tuning `σ_ω` / the initial `ω` variance, or clamping `ω` (Milestone 2.3+).
2. **Large covariance growth.** `max trace(P) ≈ 1.3e8`, driven by the large cold-start
   priors on `v, θ, ω` and untuned `Q`, mostly on lost/coasting tracks. Finite and
   non-diverging, but larger than ideal → process-noise tuning will tame it.
3. **Fast coasting state.** `max|v| = 77.6 px/frame` and `max|state| = 2451` (off-screen,
   from lost tracks extrapolated along their arc) — bounded, but a symptom of (1)/(2).
4. **`multi_predict` is loop-form** (not vectorized) → ~3× the linear tracker time;
   irrelevant end-to-end (detector dominates), optimise only if needed.
5. **ID count 92 vs KF 89** (and 1838 vs 1842 rows) — *not* compared/benchmarked here per
   instructions; noted only to confirm IDs are in the same regime (stable, not churning).

**Conclusion:** CTRV is integrated and runs stably end-to-end on KITTI 0001 with the
minimum migration and no source edits. The remaining issues are all **estimation-quality**
(ω/covariance magnitudes), not stability, and are the natural targets for the
tuning/clamping milestone — deliberately left untouched here.

*Stopped after a stable run, as instructed. No tuning, no KF benchmark.*
