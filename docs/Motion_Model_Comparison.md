# Offline Motion-Model Comparison on KITTI (open-loop, no Kalman filter)

> Pure motion-model bake-off: estimate each vehicle's instantaneous state from a short
> past window (one shared degree-2 least-squares fit → identical information for every
> model), roll each model forward, score against recorded GT. **No Kalman filter** — this
> isolates the models' raw extrapolation ability.
> Reproduce: `scratchpad/motion_models.py`; numbers in `output/kitti_analysis/motion_models.json`.

---

## 1. Protocol

- **Models:** CV, CA, CTRV, CTRA. **Horizons:** 1 / 3 / 5 / 10 steps = 0.1 / 0.3 / 0.5 / 1.0 s (10 Hz).
- **State estimation (shared, fair):** a single degree-2 least-squares fit over the past
  **W = 7** frames gives position $p$, velocity $v$, acceleration $a$ at the origin. All
  models derive their parameters from the *same* $v,a$:
  $s=|v|$, $\psi=\operatorname{atan2}(v)$, yaw rate $\omega=(v_xa_y-v_ya_x)/s^2$,
  longitudinal accel $a_\parallel=(v\cdot a)/s$. CV uses $\{p,v\}$; CA $\{p,v,a\}$;
  CTRV $\{p,s,\psi,\omega\}$; CTRA $\{p,s,\psi,\omega,a_\parallel\}$.
- **Space:** image plane (where ByteTrack and IoU live). Box **size** is predicted by a
  shared linear (CV-scale) fit for *all* models, so IoU differences reflect only the
  centre-motion model. Yaw rate clipped to ±1.5 rad/s for safety.
- **Samples:** ~17.9 k origins at H=1 down to ~13 k at H=10 (only moving objects,
  consecutive windows). Turning subset = GT heading change > 10° over the horizon.
- **Metrics:** RMSE (final-step, px), ADE (avg over the path, px), FDE (final, px),
  heading error (deg), predicted-box IoU.

---

## 2. Results — overall (all moving samples)

| H (s) | model | RMSE px | ADE px | FDE px | head° | IoU |
|---|---|---|---|---|---|---|
| 0.1 | **CV** | **9.42** | 4.66 | **4.66** | **10.1** | **0.874** |
| 0.1 | CA | 9.76 | 4.70 | 4.70 | 12.0 | 0.872 |
| 0.1 | CTRV | 9.44 | 4.70 | 4.70 | 11.2 | 0.873 |
| 0.1 | CTRA | 9.73 | 4.68 | 4.68 | 11.2 | 0.872 |
| 0.5 | **CV** | **37.24** | **12.32** | **23.15** | **16.2** | **0.611** |
| 0.5 | CA | 43.28 | 12.86 | 24.89 | 23.1 | 0.584 |
| 0.5 | CTRV | 37.97 | 12.76 | 24.20 | 21.6 | 0.588 |
| 0.5 | CTRA | 42.79 | 12.77 | 24.70 | 21.6 | 0.584 |
| 1.0 | **CV** | **72.71** | **22.11** | **51.08** | **21.7** | **0.380** |
| 1.0 | CA | 81.64 | 23.11 | 54.45 | 32.1 | 0.345 |
| 1.0 | CTRV | 75.89 | 23.65 | 55.00 | 31.8 | 0.337 |
| 1.0 | CTRA | 81.91 | 23.21 | 54.96 | 31.8 | 0.341 |

![FDE overall](figures/mm_fde_overall.png)
![IoU overall](figures/mm_iou_overall.png)

## 3. Results — turning subset (GT heading change > 10°)

| H (s) | model | RMSE px | FDE px | IoU |
|---|---|---|---|---|
| 0.5 | **CV** | **36.06** | **23.96** | **0.563** |
| 0.5 | CTRV | 37.08 | 25.36 | 0.535 |
| 0.5 | CTRA | 41.10 | 27.34 | 0.506 |
| 0.5 | CA | 41.73 | 27.70 | 0.503 |
| 1.0 | **CV** | **76.22** | **55.52** | **0.333** |
| 1.0 | CTRV | 79.87 | 60.22 | 0.287 |
| 1.0 | CTRA | 84.48 | 63.95 | 0.269 |
| 1.0 | CA | 83.95 | 63.71 | 0.267 |

![FDE turning](figures/mm_fde_turning.png)

## 4. Ranking (mean rank over 5 metrics × 4 horizons; 1 = best)

| Rank | Model | Overall | Turning |
|---|---|---|---|
| **1** | **CV** | **1.00** | **1.00** |
| 2 | CTRV | 2.55 | 2.05 |
| 3 | CTRA | 2.90 | 3.15 |
| 4 | CA | 3.55 | 3.80 |

**CV wins outright — at every horizon, on every metric, even on turning vehicles.**

---

## 5. Why CV wins open-loop — and what it means for the EKF

This looks paradoxical (§KITTI_Trajectory_Analysis showed vehicles *do* turn and
accelerate), but it is the expected open-loop result:

1. **Higher-order states amplify estimation noise.** $a$ and $\omega$ are *second-order*
   quantities; estimated from finite data they carry far higher relative noise than the
   first-order $v$. Extrapolating with a noisy $a$ (CA's $\tfrac12 a t^2$) or a noisy
   $\omega$ (CTRV/CTRA's compounding rotation) **injects more error than the curvature
   signal removes**. The tell-tale sign: CTRV/CTRA *heading* error is *worse* than CV's
   (e.g. 55° vs 44° at 1 s on turns) — the noisy $\omega$ rotates the prediction the
   wrong way more often than the right way.
2. **The maneuvering signal is small relative to that noise.** Median yaw rate is
   0.86°/s and median per-step heading change <1° (§trajectory analysis); over the
   sample the curvature benefit rarely exceeds the noise the extra states add.
3. **CA is worst** because the constant-acceleration *vector* ($t^2$ growth) is the most
   noise-sensitive and physically wrong for turning (accel should be centripetal, not
   fixed-direction). **CTRV is the best turn-aware model** — its single extra state
   ($\omega$) degrades more gracefully than CA/CTRA's acceleration term.

### The key conclusion
> **The motion model is not the bottleneck — the *state estimate* is.** CTRV/CTRA can
> only beat CV when $\omega$ (and $a_\parallel$) are **filtered**, not finite-differenced.
> This is precisely what a Kalman/Extended-Kalman filter provides and this open-loop test
> deliberately omits. So:
> - This experiment **does not refute** the EKF plan; it sets the **bar**: a CTRV/CTRA
>   *EKF* must beat the **CV open-loop FDE/IoU numbers above**, and (more fairly) a
>   **CV-EKF baseline**, to justify its extra states.
> - It **tempers the earlier CTRA lean**: open-loop, the extra acceleration state hurts
>   (CTRA < CTRV). Inside a filter the verdict may flip, but **CTRV is the safer first
>   EKF** — fewer noise-prone states, best of the turn-aware models here.

### Caveats
- **Heading-error metric is noisy** (GT heading from single-step GT-centre differences):
  trust the position/IoU metrics for ranking; heading is corroborative only.
- **Estimator-window sensitivity:** a longer/heavier-smoothed fit window denoises
  $a,\omega$ and narrows the gap — which only reinforces the conclusion that *filtering*
  is the deciding factor.
- Image-space, camera-relative frame (ego-motion included), constant-size-rate box
  prediction shared across models.

---

## 6. Bottom line

| Question | Answer |
|---|---|
| Best *open-loop* motion model on KITTI? | **CV**, at all horizons and on turns. |
| Best *turn-aware* model? | **CTRV** (CTRA and CA are worse open-loop). |
| Does this kill the EKF idea? | **No** — it shows the EKF's *filtering of $\omega$* is the whole point; the EKF must clear the CV bar set here. |
| Revised model pick for the EKF? | **CTRV-EKF first** (safer than CTRA), validated against a **CV-EKF baseline**; only add the CTRA acceleration state if the filtered estimate proves it earns its keep. |
