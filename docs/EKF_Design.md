# Extended Kalman Filter Design for Vehicle Tracking in ByteTrack

> A mathematical design document. No code.
> Target platform: NVIDIA GTX 1650 (4 GB), KITTI Tracking (10 Hz), YOLOX-S detector,
> the unmodified ByteTrack association layer.
> Companion to `Kalman_Filter_Analysis.md` (which dissects the existing linear KF).

---

## 1. Design constraints and scope

ByteTrack tracks **bounding boxes in image space**. A detection is
$\mathbf z=(c_x,c_y,a,h)$ — center, aspect ratio $a=w/h$, height. Two constraints
shape the design:

1. **Drop-in replacement.** The EKF must preserve the
   `initiate / predict / multi_predict / update / project / gating_distance`
   interface so that `BYTETracker`, `matching.py`, and the track lifecycle stay
   untouched (the only tracker-side coupling is that `byte_tracker.py` reads
   `mean[:4]` as the box and `mean[7]` as $\dot h$).
2. **Measurement = box, in image pixels.** Unless we re-project to a ground plane
   (§9.3), the measurement model maps state → box and is *linear*. **All
   nonlinearity therefore lives in the motion (process) model.** This is why CTRV —
   not the measurement — is what forces an EKF.

### 1.1 Common architecture: decoupled motion + scale

In every model below the state splits into a **center-motion** block and a
**scale** block, which evolve independently:

$$
\mathbf x=\big[\underbrace{\text{center motion}}_{\text{model-specific}}\;\big|\;\underbrace{a,\;h,\;\dot a,\;\dot h}_{\text{constant-velocity scale (shared)}}\big].
$$

The scale block uses the **same constant-velocity sub-model as the original filter**
(it is well-behaved and box size drifts slowly). Only the center block changes
between CV / CA / CTRV. The shared measurement is

$$
\mathbf z=h(\mathbf x)=\mathbf H\mathbf x=(c_x,c_y,a,h),
$$

with $\mathbf H$ a constant selection matrix in **all three** models, so the
measurement Jacobian $\mathbf H_k=\mathbf H$ is constant and the EKF correction step
is structurally identical to the linear KF (see `Kalman_Filter_Analysis.md` §5).

### 1.2 EKF recursion (reference)

Predict: $\;\mathbf x^-=f(\mathbf x^+),\;\;\mathbf P^-=\mathbf F_k\mathbf P^+\mathbf F_k^{\mathsf T}+\mathbf Q,\;\;\mathbf F_k=\partial f/\partial\mathbf x|_{\mathbf x^+}$.
Update: $\;\mathbf y=\mathbf z-\mathbf H\mathbf x^-,\;\;\mathbf S=\mathbf H\mathbf P^-\mathbf H^{\mathsf T}+\mathbf R,\;\;\mathbf K=\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1},$
$\;\mathbf x^+=\mathbf x^-+\mathbf K\mathbf y,\;\;\mathbf P^+=(\mathbf I-\mathbf K\mathbf H)\mathbf P^-$.

Notation: $T=\Delta t$ (for KITTI, $T=0.1\,$s); $s_p=\tfrac1{20}$, $s_v=\tfrac1{160}$
as in the original; $h$ = current height estimate.

---

## 2. Model A — Constant Velocity (CV) — the baseline

**State (8):** $\;\mathbf x=[c_x,c_y,a,h,\dot c_x,\dot c_y,\dot a,\dot h]^{\mathsf T}$.

**Process (linear):** $\;\mathbf x^-=\mathbf F_{CV}\mathbf x$,
$\;\mathbf F_{CV}=\left[\begin{smallmatrix}\mathbf I_4 & T\mathbf I_4\\ \mathbf 0 & \mathbf I_4\end{smallmatrix}\right]$.

**Measurement:** $\;\mathbf H=[\mathbf I_4\,|\,\mathbf 0_4]$ (4×8).

**Jacobian:** $\;\mathbf F_k=\mathbf F_{CV}$ (constant — **no EKF needed; this is a linear KF**).

**Process noise** $\mathbf Q_{CV}=\operatorname{diag}(\sigma_Q^2)$, height-scaled
(exactly the original §2.3).

**Measurement noise** $\mathbf R=\operatorname{diag}\!\big((s_p h)^2,(s_p h)^2,\sigma_a^2,(s_p h)^2\big)$, $\sigma_a=10^{-1}$.

**Character:** propagates a straight line at fixed image-velocity. Curvature and
acceleration are absorbed only by $\mathbf Q$. This is the reference the EKF must beat.

---

## 3. Model B — Constant Acceleration (CA)

**State (10):** add center accelerations
$\;\mathbf x=[c_x,c_y,a,h,\dot c_x,\dot c_y,\dot a,\dot h,\ddot c_x,\ddot c_y]^{\mathsf T}$
(acceleration added to the **center** only; scale stays CV).

**Process (linear), per center axis** (e.g. $x$):
$$
c_x^-=c_x+\dot c_x T+\tfrac12\ddot c_x T^2,\quad
\dot c_x^-=\dot c_x+\ddot c_x T,\quad
\ddot c_x^-=\ddot c_x ,
$$
scale block as CV. The transition $\mathbf F_{CA}$ (10×10) is **constant** ⇒ again a
**linear KF**, no EKF required.

**Measurement:** $\;\mathbf H=[\mathbf I_4\,|\,\mathbf 0_{4\times6}]$ (selects $c_x,c_y,a,h$).

**Jacobian:** $\;\mathbf F_k=\mathbf F_{CA}$ (constant).

**Process noise (white-noise jerk, PSD $q_j$), per center axis** with substate
$(c,\dot c,\ddot c)$:
$$
\mathbf Q_{\text{axis}}=q_j\begin{bmatrix}
\tfrac{T^5}{20}&\tfrac{T^4}{8}&\tfrac{T^3}{6}\\[2pt]
\tfrac{T^4}{8}&\tfrac{T^3}{3}&\tfrac{T^2}{2}\\[2pt]
\tfrac{T^3}{6}&\tfrac{T^2}{2}&T\end{bmatrix},
$$
block-diagonal over the two center axes; scale block as CV.

**Measurement noise:** identical $\mathbf R$ as §2.

**Character:** models longitudinal **speed change** (braking / a vehicle approaching
the moving ego-camera, which *accelerates in the image* by perspective). But the
predicted path is still a parabola in fixed image axes — over a sustained turn it does
**not** maintain curvature, so it shares CV's failure mode on cornering.

---

## 4. Model C — Constant Turn-Rate and Velocity (CTRV) — nonlinear

**State (9):** $\;\mathbf x=[c_x,c_y,v,\theta,\omega,\;a,h,\dot a,\dot h]^{\mathsf T}$,
where $v$ = image-plane speed of the center, $\theta$ = heading (from the $x$-axis),
$\omega$ = yaw (turn) rate. Scale block CV.

**Process (nonlinear).** With $\theta'=\theta+\omega T$ and $\omega\neq0$:
$$
\begin{aligned}
c_x^-&=c_x+\frac{v}{\omega}\big(\sin\theta'-\sin\theta\big)\\
c_y^-&=c_y+\frac{v}{\omega}\big(\cos\theta-\cos\theta'\big)\\
v^-&=v,\qquad \theta^-=\theta+\omega T,\qquad \omega^-=\omega,
\end{aligned}
$$
scale block as CV. **Singularity-free limit** $\omega\to0$ (straight driving):
$$
c_x^-=c_x+vT\cos\theta,\qquad c_y^-=c_y+vT\sin\theta .
$$

**Measurement:** $\;\mathbf H$ selects $(c_x,c_y,a,h)$ from the 9-vector — **linear,
constant**.

**Process Jacobian $\mathbf F_k$ (center 5×5 block; scale block is the CV 4×4).**
For $\omega\neq0$:
$$
\mathbf F_k^{\text{ctrv}}=
\begin{bmatrix}
1 & 0 & \dfrac{\sin\theta'-\sin\theta}{\omega} & \dfrac{v(\cos\theta'-\cos\theta)}{\omega} & J_{x\omega}\\[8pt]
0 & 1 & \dfrac{\cos\theta-\cos\theta'}{\omega} & \dfrac{v(\sin\theta'-\sin\theta)}{\omega} & J_{y\omega}\\[8pt]
0 & 0 & 1 & 0 & 0\\
0 & 0 & 0 & 1 & T\\
0 & 0 & 0 & 0 & 1
\end{bmatrix}
$$
with
$$
J_{x\omega}=\frac{vT}{\omega}\cos\theta'-\frac{v}{\omega^2}\big(\sin\theta'-\sin\theta\big),\qquad
J_{y\omega}=\frac{vT}{\omega}\sin\theta'-\frac{v}{\omega^2}\big(\cos\theta-\cos\theta'\big).
$$
**Jacobian limit $\omega\to0$** (use to avoid division blow-up):
$$
\frac{\partial c_x^-}{\partial v}\!\to\! T\cos\theta,\;\;
\frac{\partial c_x^-}{\partial\theta}\!\to\! -vT\sin\theta,\;\;
J_{x\omega}\!\to\! -\tfrac12 vT^2\sin\theta,
$$
$$
\frac{\partial c_y^-}{\partial v}\!\to\! T\sin\theta,\;\;
\frac{\partial c_y^-}{\partial\theta}\!\to\! vT\cos\theta,\;\;
J_{y\omega}\!\to\! \tfrac12 vT^2\cos\theta .
$$
A small threshold (e.g. $|\omega|<10^{-3}$) switches to the limit forms.

**Process noise (longitudinal accel $\nu_a\!\sim\!\mathcal N(0,\sigma_a^2)$ and yaw
accel $\nu_\omega\!\sim\!\mathcal N(0,\sigma_\omega^2)$):**
$\;\mathbf Q_{\text{ctrv}}=\mathbf G\,\operatorname{diag}(\sigma_a^2,\sigma_\omega^2)\,\mathbf G^{\mathsf T}$,
$$
\mathbf G=\begin{bmatrix}
\tfrac12 T^2\cos\theta & 0\\
\tfrac12 T^2\sin\theta & 0\\
T & 0\\
0 & \tfrac12 T^2\\
0 & T
\end{bmatrix}.
$$
Scale block keeps the CV $\mathbf Q$.

**Measurement noise:** identical $\mathbf R$ as §2.

**Initialization.** From the first detection: $c_x,c_y,a,h$ measured; set $v=0,\theta=0,\omega=0$ with **large** variances. Better (two-frame init): once a second detection associates,
$$
\theta_0=\operatorname{atan2}(\Delta c_y,\Delta c_x),\qquad v_0=\frac{\lVert\Delta\mathbf p\rVert}{T},\qquad \omega_0=0,
$$
with moderate $v,\theta$ variance and large $\omega$ variance.

**Character:** the only model here that *sustains curvature* — it propagates an arc of
constant radius $r=v/\omega$, matching a turning vehicle.

---

## 5. Side-by-side (task 3 summary)

| | CV | CA | CTRV |
|---|---|---|---|
| state dim $n$ | 8 | 10 | 9 |
| center states | $c_x,c_y,\dot c_x,\dot c_y$ | $+\,\ddot c_x,\ddot c_y$ | $c_x,c_y,v,\theta,\omega$ |
| process | linear | linear | **nonlinear (sin/cos)** |
| filter required | linear KF | linear KF | **EKF** |
| measurement | $\mathbf H=[\mathbf I_4|\mathbf 0]$ | $[\mathbf I_4|\mathbf 0]$ | selection, **linear** |
| process Jacobian | $\mathbf F$ const | $\mathbf F$ const | $\mathbf F_k(\mathbf x)$ state-dependent |
| meas. Jacobian | $\mathbf H$ const | const | const |
| process noise | diag (height-scaled) | jerk PSD | $\mathbf G\,\mathrm{diag}(\sigma_a^2,\sigma_\omega^2)\,\mathbf G^{\mathsf T}$ |
| meas. noise $\mathbf R$ | height-scaled diag (shared) | shared | shared |
| sustains curvature? | no | no (parabola) | **yes (arc)** |

> Key theoretical point: **CV and CA are linear** — they do not need an EKF at all.
> CTRV is the model that genuinely motivates the "Extended" KF in this project.

---

## 6. Which model best fits KITTI vehicle trajectories (task 2)

### 6.1 KITTI characteristics that matter

- **Frame rate is 10 Hz** ($T=0.1\,$s) — *3× larger steps than the 30 fps the
  original constants were tuned for*. Larger $T$ ⇒ within-step nonlinearity (curvature)
  is **more** pronounced ⇒ CV's straight-line error per step grows. This favors CTRV.
- **Moving ego-vehicle.** KITTI is filmed from a driving car. Even a *stationary* or
  straight-moving target sweeps a **curved, accelerating** path in the image due to
  ego-motion + perspective. This injects both apparent acceleration (favoring CA) and
  apparent rotation/curvature (favoring CTRV).
- **Maneuver mix.** Long straight segments (highway/residential) where CV≈CTRV≈CA, and
  **intersection turns / ego-turns** where CV and CA lag the corner — and corner lag is
  exactly what produces **ID switches**, the discrete failures that dominate MOTA/IDF1
  losses.
- **Perspective scale change.** Approaching vehicles grow in the image; this is a
  height/scale acceleration handled by the (shared) scale sub-model, partly motivating
  a CA scale block as a refinement (out of scope here).

### 6.2 Proposed empirical evaluation (thesis methodology)

Fit each model to KITTI **ground-truth** tracks (`label_02`, class `Car`/`Van`), whose
boxes give image-plane center trajectories, and report:

1. **One-step prediction residual RMSE** $\;\lVert\mathbf z_k-\mathbf H f(\mathbf x^+_{k-1})\rVert$, split by *straight* vs *turning* sub-segments (label turning frames by $|\hat\omega|$ above a threshold estimated from finite differences).
2. **Normalized Innovation Squared (NIS)** $\;\epsilon_k=\mathbf y_k^{\mathsf T}\mathbf S_k^{-1}\mathbf y_k$, checking consistency against the $\chi^2_4$ band ($\bar\epsilon\approx4$, 95% gate $9.49$). Over/under-confident filters fall outside the band.
3. **Average innovation log-likelihood** $\;-\tfrac12\sum_k(\log|2\pi\mathbf S_k|+\epsilon_k)$.
4. **Downstream MOT metrics** (MOTA, IDF1, **IDsw**) on the tracking pipeline — the ultimate arbiter.

### 6.3 Expected outcome (reasoned)

- On **straight** segments all three are statistically indistinguishable (CTRV reduces
  to CV at $\omega\!\to\!0$).
- On **turning** segments CTRV gives the lowest residual and the most consistent NIS,
  because it is the only model that sustains a turn rate; CV and CA accumulate
  cross-track error that triggers gating/IoU failures → ID switches.
- CA improves **longitudinal** (approach/brake) residual over CV but **not** the
  cornering error that hurts IDF1 most.

**Conclusion:** CTRV is expected to best match the *failure-driving* portion of KITTI
trajectories. If the empirical accel distribution turns out to dominate over yaw rate,
the natural upgrade is **CTRA** (CTRV + longitudinal acceleration), at +1 state.

---

## 7. Computational complexity (task 4)

Per **track**, per **frame** (state dim $n$, measurement dim $m=4$):

| Step | Cost | CV $n{=}8$ | CA $n{=}10$ | CTRV $n{=}9$ |
|---|---|---|---|---|
| mean predict | $O(n^2)$ (or $O(1)$ closed form) | matmul | matmul | **+ ~4 trig, ~20 flops** |
| Jacobian build | — / $O(1)$ | const | const | $O(1)$ fill of 5×5 |
| cov. predict $\mathbf F\mathbf P\mathbf F^{\mathsf T}$ | $O(n^3)$ | $512$ | $1000$ | $729$ |
| project $\mathbf H\mathbf P\mathbf H^{\mathsf T}{+}\mathbf R$ | $O(n^2 m)$ | small | small | small |
| gain $\mathbf K=\mathbf P\mathbf H^{\mathsf T}\mathbf S^{-1}$ | $O(m^3{+}n m^2{+}n^2 m)$ | $m^3{=}64$ | — | — |
| state/cov update | $O(n^2 m)$ | small | small | small |

Relative arithmetic (dominated by the $O(n^3)$ covariance predict): **CV ≈ 0.5k,
CTRV ≈ 0.7k, CA ≈ 1.0k flops/track** plus, for CTRV, a handful of transcendental
(`sin`/`cos`) evaluations. CTRV's *extra* cost over CV is the Jacobian fill +
~4 trig calls — a constant, not a scaling, term.

All three are $O(n^3)$ per track and **$O(N n^3)$ per frame** for $N$ tracks. With
$N\!\sim\!10$–$40$ and $n\!\le\!10$, this is **a few thousand to tens of thousands of
flops per frame** — utterly negligible next to YOLOX-S ($\sim$27 GFLOPs/frame).

---

## 8. Runtime impact on the GTX 1650 (task 5)

**Where the work runs:** the detector (YOLOX-S) runs on the **GPU**; the Kalman/EKF
math runs on the **CPU** in NumPy. They do not compete for the same resource.

**Measured baseline (Phase 3, seq 0001):** ~22–24 FPS steady-state, i.e. ~**40–45 ms
per frame**, essentially all of it YOLOX-S inference + NMS on the GTX 1650.

**Filter budget estimate.** For small matrices, NumPy is dominated by **per-call Python
overhead** (~1–3 µs/call), not flops. A CV predict+update is ~15–25 NumPy calls ⇒
~30–60 µs/track if looped; the original **vectorizes `multi_predict`** across all
tracks, cutting this sharply. Per frame:

| Quantity | CV | CTRV |
|---|---|---|
| filter time / frame ($N{=}30$, vectorized predict) | ~0.5–1.0 ms | ~0.8–1.5 ms |
| extra vs detector (~42 ms) | ~1–2 % | ~2–3 % |
| projected FPS change | ~22.0 → ~21.8 | ~22.0 → ~21.6 |

CTRV adds vectorized `sin`/`cos` over the track batch and a per-track 5×5 Jacobian fill
— microseconds. **Net: the EKF/CTRV choice changes end-to-end FPS by well under 1 FPS;
it is within run-to-run noise.** The bottleneck is and remains the detector.

**Caveats:** (a) keep `multi_predict` **vectorized** (avoid Python per-track loops, or
the constant-factor overhead grows with $N$); (b) the GTX 1650's 4 GB is a *detector*
constraint (already satisfied at YOLOX-S 640px), not a filter constraint — the EKF's
memory is kilobytes.

---

## 9. Recommendation (task 6)

### 9.1 Recommended model: **CTRV** (image-space center) + CV scale — a **9-state EKF**

Rationale:
1. **It targets the baseline's actual failure mode.** CV (and CA) lag on turns;
   corner lag is what causes the ID switches that most damage IDF1/MOTA. CTRV is the
   minimal model that sustains curvature.
2. **KITTI's 10 Hz amplifies the benefit** — large $T$ makes per-step curvature error
   larger, exactly where CTRV helps.
3. **It is the model that justifies an EKF** (CV/CA are linear), making it the
   scientifically interesting comparison for the thesis.
4. **Cost is negligible** on the GTX 1650 (§8) — no real-time penalty.
5. **Drop-in.** Measurement stays linear; only `predict`/`multi_predict`/`initiate`
   change; the ByteTrack association layer is untouched (mind the `mean[:4]` / `mean[7]`
   index coupling — the state must keep $(c_x,c_y,a,h)$ recoverable, which the proposed
   layout does).

### 9.2 Why not the others
- **CA** is dominated for this objective: still linear (no sustained curvature), more
  states than CTRV, and it fixes longitudinal lag — the *less* damaging error — while
  leaving cornering (the ID-switch driver) unaddressed.
- **CV** is the baseline we are trying to beat.

### 9.3 Caveats and documented extensions
- **Image-space approximation.** True CTRV is a *ground-plane* model; applying it in
  pixels conflates real motion with perspective and ego-motion. The high-fidelity
  alternative projects the box's ground-contact point to **BEV** via KITTI calibration
  and runs CTRV in metric coordinates — but that makes the **measurement model
  nonlinear** (image↔ground homography), requiring a genuine measurement Jacobian
  $\mathbf H_k$ and per-track calibration. Recommended as *future work*, not the
  baseline EKF.
- **Constant-speed assumption.** If the KITTI fit (§6.2) shows longitudinal
  acceleration dominates, upgrade CTRV → **CTRA** (+1 state, $\dot v$); the EKF
  machinery is identical, only $f$, $\mathbf F_k$, $\mathbf G$ grow by one row/column.
- **Tuning.** $\sigma_a,\sigma_\omega$ (process) and the height-scaled $\mathbf R$ must
  be re-tuned for $T=0.1\,$s; validate with the NIS consistency test (§6.2).
- **Numerics.** Use the $\omega\!\to\!0$ limit forms (§4) to avoid the $1/\omega$
  singularity; keep covariance symmetric (use the $\mathbf P-\mathbf K\mathbf S\mathbf K^{\mathsf T}$ form).

---

## 10. One-line recommendation

Adopt a **9-state CTRV Extended Kalman Filter** (nonlinear constant-turn-rate center
motion + constant-velocity scale, linear box measurement) as the EKF for ByteTrack
vehicle tracking on KITTI: it directly attacks cornering-induced ID switches, needs an
EKF (unlike CV/CA), and costs effectively nothing on the GTX 1650 — with **CTRA** and
**BEV re-projection** documented as the next fidelity steps.
