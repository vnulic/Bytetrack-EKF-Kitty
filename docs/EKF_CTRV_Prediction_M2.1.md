# Milestone 2.1 — CTRV Prediction Model (deliverables)

> Scope: the nonlinear **prediction** model only (`f`, Jacobian `F`, process noise `Q`,
> small-ω fallback) inside a CTRV subclass of the validated M1 EKF.
> **Not integrated into ByteTrack.** No tracker/association/lifecycle code touched.

## 1. Modified files

| File | Change |
|---|---|
| `ByteTrack/yolox/tracker/ekf.py` | Added `import math`; appended class **`CTRVExtendedKalmanFilter(ExtendedKalmanFilter)`**. Overrides only the model hooks `_f`, `_jacobian_f`, `_process_noise`, `initiate`, `multi_predict`, and sets `H = [I₄∣0]` (4×9). **Inherits unchanged** from M1: `predict`, `project`, `update`, `gating_distance`, `_h`, `_jacobian_h`, `_measurement_noise`. |
| `scratchpad/test_ctrv_predict.py` | New standalone unit-test (outside the repo). |

No other files modified. `BYTETracker`, `matching.py`, `BaseTrack`, association, Hungarian,
IoU, lifecycle, and the EKF public API are **untouched**.

## 2. Mathematics implemented

**State (Layout B, 9-D), `dt = T = 1` frame:**
`x = [cx, cy, a, h, v, θ, ω, va, vh]`, with `mean[:4] = [cx, cy, a, h]` preserved.

**Transition `f(x)`** — exact CTRV for `|ω| ≥ ε` (`ε = 1e-4`):
$$
c_x' = c_x + \tfrac{v}{\omega}\big(\sin(\theta+\omega T)-\sin\theta\big),\quad
c_y' = c_y + \tfrac{v}{\omega}\big(\cos\theta-\cos(\theta+\omega T)\big)
$$
small-ω **first-order fallback** for `|ω| < ε` (singularity-free, *consistent with its Jacobian*):
$$
c_x' = c_x + vT\cos\theta - \tfrac12 vT^2\omega\sin\theta,\quad
c_y' = c_y + vT\sin\theta + \tfrac12 vT^2\omega\cos\theta
$$
common to both: `a'=a+va·T, h'=h+vh·T, v'=v, θ'=θ+ω·T, ω'=ω, va'=va, vh'=vh`.

**Analytic Jacobian `F = ∂f/∂x`** (9×9): identity + constant couplings
`F[2,7]=F[3,8]=F[5,6]=T`, plus the centre-motion block (exact branch):
$$
\tfrac{\partial c_x'}{\partial v}=\tfrac{\sin\theta'-\sin\theta}{\omega},\;
\tfrac{\partial c_x'}{\partial\theta}=\tfrac{v}{\omega}(\cos\theta'-\cos\theta),\;
\tfrac{\partial c_x'}{\partial\omega}=\tfrac{vT}{\omega}\cos\theta'-\tfrac{v}{\omega^2}(\sin\theta'-\sin\theta)
$$
(and the symmetric `cy` rows; the fallback uses the derivatives of the Taylor form, e.g.
`∂cx'/∂ω = −½vT²sinθ`). `θ' = θ+ωT`. Derived **analytically**, not numerically.

**Process noise `Q`** (9×9): CTRV motion block driven by longitudinal- and yaw-acceleration
noise, `Qₘ = G·diag(σ_a², σ_ω²)·Gᵀ` over `[cx,cy,v,θ,ω]` with
$$
G=\big[\tfrac12T^2\cosθ,\;\tfrac12T^2\sinθ,\;T,\;0,\;0;\;\;0,0,0,\tfrac12T^2,T\big]^{\!\top},
$$
`σ_a = (1/20)·h` (height-scaled long. accel), `σ_ω = 0.1` rad/frame²; plus the original
constant-velocity **scale** diagonal `Q[a]=(1e-2)², Q[h]=(h/20)², Q[va]=(1e-5)², Q[vh]=(h/160)²`.

**`initiate(cx,cy,a,h)`** → `x=[cx,cy,a,h,0,0,0,0,0]`; covariance diagonal with large
priors on the unobserved `v` (`10·h/160`), `θ` (`π`), `ω` (`1.0`).

## 3. Unit-test results (28/28 PASS)

| Group | Checks | Result |
|---|---|---|
| Straight motion (ω=0) | cx/cy/θ/v/ω/a/h advance correctly | ✅ exact |
| Constant-radius circle | 20 steps stay on the ICR circle; v, ω preserved; θ advances | ✅ radius err 1.4e-14 |
| **Analytic Jacobian vs central finite difference** | straight, circle, slow-turn, fallback, exact | ✅ max err **4.4e-7** |
| ω≈0 branch consistency | exact vs fallback formula at ω=ε; finiteness; Jacobian jump | ✅ 3.3e-9 / jump 6.6e-5 |
| Process noise Q | symmetric, PSD, 9×9, finite | ✅ |
| Covariance / stability | initiate shapes; 200-step predict finite+symmetric+PSD; trace grows | ✅ |
| multi_predict | equals looped per-track predict | ✅ |

## 4. Known limitations

1. **Not integrated** (by design) — no end-to-end ByteTrack run yet; the migration
   freeze-index change (`mean[7]→[8]`) and filter injection are deferred to the next milestone.
2. **Process noise is *initial* tuning**, not optimized: `σ_a = h/20`, `σ_ω = 0.1` rad/frame²
   are reasonable placeholders, not fit to KITTI. Tuning (e.g. via NIS consistency) is a later step.
3. **`multi_predict` is a Python loop** (correct, not vectorized) per the "do not optimize"
   constraint — acceptable (tracker is ~1 ms/frame vs ~44 ms detector), vectorize later if needed.
4. **`dt = 1` frame convention:** `v` is px/frame, `ω` rad/frame. A real-time-seconds `dt`
   would require rescaling noise and limits.
5. **Cold start:** a single detection carries no heading/speed, so `v=θ=ω=0` with large
   variance; expect a 1–2 frame warm-up before CTRV curvature contributes (inherent to CTRV).
6. **Tiny Jacobian branch discontinuity** (~6.6e-5) at `|ω|=ε` from the first-order fallback —
   negligible for the EKF, removable with a higher-order expansion if ever needed.
7. **Scale (a,h) stays linear CV** with the original diagonal Q — intentional; aspect/height
   are decoupled from the turn model.

*Stopped here — prediction model passes all tests; integration not started.*
