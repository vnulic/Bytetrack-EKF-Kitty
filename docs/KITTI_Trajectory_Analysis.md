# KITTI Tracking — Vehicle Trajectory Analysis

> Empirical study of the **entire KITTI tracking training split** (21 sequences) to
> ground the EKF motion-model choice. Analysis only — no EKF implemented.
> Reproducible via `scratchpad/analyze_kitti.py`; raw numbers in
> `output/kitti_analysis/stats.json`; figures in `docs/figures/`.

---

## 1. Method & data

- **Source:** GT labels `data_tracking_label_2/training/label_02` (21 sequences).
  Each line carries the 2D box **and** 3D camera-frame position `(loc_x, loc_z)` and
  heading `rotation_y`, so we can compute *physical* kinematics, not just pixel motion.
- **Vehicles:** `Car`, `Van`, `Truck`. **649 tracks** (Car 579, Van 57, Truck 13);
  621 had ≥5 moving frames and were classified.
- **Frame:** all kinematics are in the **observation (camera-relative) frame** at
  **10 Hz** ($\Delta t=0.1$ s). This frame is *non-inertial* — it includes ego-vehicle
  motion — which is intentional: it is exactly the frame the ByteTrack filter operates
  in. *(Caveat: ego-rotation appears as a coherent apparent yaw on all objects; isolating
  target-only motion would need oxts/pose data not bundled with the tracking split.)*
- **Definitions:** a frame is *moving* if BEV speed ≥ 0.5 m/s; *turning* if
  |yaw rate| > 5°/s. Acceleration/curvature use 5-tap edge-smoothed positions to
  suppress GT differentiation noise (values above 12 m/s² discarded as noise).

**Dataset scale:** mean track length 49 frames (median 32, max 643);
**28 181 moving frame-steps** analysed.

---

## 2. Kinematic distributions (objective 2)

| Quantity | mean | median | p95 | p99 |
|---|---|---|---|---|
| Speed, BEV (m/s) | 8.24 | 7.52 | 21.41 | — |
| Speed, image (px/frame) | 10.11 | — | 35.97 | — |
| \|Yaw rate\| (deg/s) | 3.26 | 0.86 | 18.37 | 29.81 |
| \|Heading change\| / step (deg) | 0.33 | — | 1.84 | — |
| \|Curvature\| (1/m) | — | 0.0023 | 0.0430 | — |
| \|Acceleration\| (m/s²) | — | 0.66 | 3.81 | — |

Speed ≈ 8 m/s mean (~30 km/h), tail to ~21 m/s (~77 km/h). Curvature median
0.0023 /m ⇒ radius ~435 m (essentially straight); p95 0.043 /m ⇒ radius ~23 m
(intersection-scale turns). Acceleration median 0.66 m/s², p95 3.81 m/s² — realistic
braking/accel magnitudes.

![speed](figures/kitti_speed.png)
![yaw rate](figures/kitti_yawrate.png)

The **yaw-rate histogram is the key picture**: a sharp spike at 0°/s (straight
cruising) with **heavy symmetric tails** (turning). The red lines mark the ±5°/s
turning threshold.

![heading change](figures/kitti_dheading.png)
![curvature](figures/kitti_curvature.png)
![acceleration](figures/kitti_accel.png)

---

## 3. Trajectory classification (objectives 3 & 4)

Per moving track, from cumulative / net heading change (`rotation_y`) and heading-rate
sign reversals:

| Category | Definition | Share | Count |
|---|---|---|---|
| **Straight** | cumulative \|Δheading\| < 15° | **76.2 %** | 473 |
| **Gentle turn** | net turn 15–45° | **14.7 %** | 91 |
| **Sharp turn** | net turn ≥ 45° | **7.7 %** | 48 |
| **Lane change** | net ≈ 0 but ≥20° cumulative with a heading-rate reversal | **1.4 %** | 9 |

![categories](figures/kitti_categories.png)
![sample trajectories](figures/kitti_sample_traj.png)

> **~24 % of vehicle tracks are non-straight** (gentle + sharp + lane change).
> Lane changes are under-counted (1.4 %) — they are subtle (~5–10° transient swings)
> and partly masked by `rotation_y` noise and the camera frame; treat as a lower bound.

---

## 4. Is a Constant-Turn-Rate model statistically justified? (objective 5)

Two independent pieces of evidence say **yes, but selectively**:

1. **Turning is common enough to matter.** **16.3 %** of all moving frame-steps exceed
   5°/s yaw rate, and **23.8 %** of tracks turn meaningfully. This is a minority but a
   substantial one — and (see §5) it is the population where CV mispredicts most.
2. **Turning is a *persistent* (correlated) process, not white noise.** The lag-1
   autocorrelation of yaw rate within tracks is **0.733**. A CV filter treats turning
   as zero-mean white process noise; an autocorrelation this high means yaw rate is
   strongly self-predictive frame-to-frame — i.e. it carries *state*. Modelling that
   state explicitly (the $\omega$ of CTRV) is exactly the statistically-correct response
   to a high-autocorrelation residual; folding it into CV's $\mathbf Q$ is not.

**Verdict:** CTRV is **statistically justified** as the motion model, with the
understanding that its benefit is **concentrated on the ~16–24 % turning population**
(the rest of the time CTRV degenerates to CV at $\omega\!\to\!0$, costing nothing).

---

## 5. How many trajectories violate Constant Velocity? (objective 6)

CV assumes a constant velocity *vector* — constant speed **and** constant direction.
Splitting the violation:

| Violation type | Threshold | Tracks |
|---|---|---|
| **Direction** (turning) | cumulative heading > 15° | **23.8 %** |
| **Speed** (longitudinal accel) | smoothed max \|a\| > 1.5 m/s² | **73.4 %** |
| **Either (any CV violation)** | — | **73.9 %** |

So **~74 % of vehicle tracks violate CV** in some form. The magnitude is what matters,
captured by the **CV straight-line prediction error** vs horizon:

| Horizon | Turning frames | Straight frames | Ratio |
|---|---|---|---|
| 0.3 s | 0.141 m | 0.068 m | 2.1× |
| 0.5 s | 0.297 m | 0.147 m | 2.0× |
| 1.0 s | **0.853 m** | 0.444 m | 1.9× |

![CV prediction error](figures/kitti_cv_error.png)

**Reading this:** per single frame (0.1 s) CV is excellent — heading change is <1°/step
median, so the *update* step barely needs a better model. CV error only becomes
material under **multi-step prediction** (coasting through occlusions / missed
detections), where on turning vehicles it reaches ~0.85 m at 1 s — **~2× the straight
error**, and large enough relative to a vehicle box to break IoU gating and cause ID
switches. This is precisely the regime where ByteTrack predicts *lost* tracks forward.

---

## 6. Implications for the EKF design

1. **CTRV is justified, and aimed at the right failure.** Turns are a persistent,
   correlated minority (autocorr 0.73; ~16 % of frames) and are where CV's multi-step
   prediction error roughly doubles — the cross-track error that drives ID switches.
2. **Honest nuance — speed variation is *more pervasive* than turning** (73 % of tracks
   vs 24 %). Most CV violation is longitudinal (braking/approach, amplified in the
   camera frame by ego-motion + perspective), which pure CTRV (constant speed) does
   **not** model. This empirically **strengthens the case for CTRA** (CTRV + longitudinal
   acceleration) that the design doc flagged as the upgrade path — the data now backs it
   with numbers rather than intuition.
3. **A filtered turn-rate is essential.** A side-finding: estimating yaw rate by raw
   finite differences is so noisy that a naive constant-turn extrapolation does *worse*
   than CV. The EKF's value depends on its $\omega$ state being **filtered** — which is
   exactly what the recursive estimator provides and a finite-difference heuristic does
   not. This validates using an EKF (a filter) rather than a geometric turn predictor.
4. **Tuning targets from the data:** $\Delta t = 0.1$ s; speed ~8 m/s (process-noise
   scale); yaw-rate process noise sized to the observed spread (p95 ≈ 18°/s ≈ 0.32 rad/s);
   longitudinal accel std ~ p95 3.8 m/s² for a CTRA variant.

**Bottom line:** the dataset confirms the design recommendation — a turn-aware EKF is
warranted — and refines it: **CTRA (CTRV + acceleration)** is the empirically best-matched
model, since KITTI vehicles violate CV through *both* turning (24 %) and, more often,
speed change (73 %). A pure-CTRV EKF remains a valid, lighter first step that captures
the cornering errors most responsible for ID switches.
