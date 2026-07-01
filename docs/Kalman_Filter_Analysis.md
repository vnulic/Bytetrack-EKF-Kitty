# ByteTrack — Kalman Filter: Complete Mathematical Analysis

> Subject: `yolox/tracker/kalman_filter.py` (the linear, constant-velocity filter).
> Purpose: full mathematical understanding before extending it to an EKF.
> No code — derivations only. Symbols match the implementation.

Notation: a track's state at frame $k$ is the random vector $\mathbf{x}_k$.
$\mathbf{x}^-_k$ = predicted (a priori) estimate, $\mathbf{x}^+_k$ = corrected
(a posteriori) estimate. $\mathbf{P}$ is the corresponding covariance. $\Delta t = 1$
(one frame).

---

## 1. State and measurement (tasks 2 & 3)

### 1.1 State vector — why dimension 8

$$
\mathbf{x} = \big[\,c_x,\; c_y,\; a,\; h,\; \dot c_x,\; \dot c_y,\; \dot a,\; \dot h\,\big]^{\mathsf T}\in\mathbb{R}^{8}
$$

- $c_x, c_y$ — bounding-box **center** (pixels)
- $a = w/h$ — **aspect ratio**
- $h$ — box **height** (pixels)
- $\dot c_x,\dot c_y,\dot a,\dot h$ — the **time-derivatives** of those four.

There are **4 descriptive quantities** $(c_x,c_y,a,h)$ that fully specify a box.
A **constant-velocity** model augments each quantity with its first derivative so
the filter can extrapolate motion. Hence

$$
\dim(\mathbf{x}) = \underbrace{4}_{\text{position-like}} + \underbrace{4}_{\text{velocity-like}} = 8 .
$$

If we used a constant-**acceleration** model the dimension would be $4\times3=12$;
a static (no-velocity) model would be $4$. ByteTrack chooses the middle ground: 8.

### 1.2 Measurement vector — why dimension 4

The object detector (YOLOX) returns one **bounding box per detection**. Converted to
the filter's parametrization the measurement is

$$
\mathbf{z} = \big[\,c_x,\; c_y,\; a,\; h\,\big]^{\mathsf T}\in\mathbb{R}^{4}.
$$

We observe **only the four box descriptors**; the **velocities are hidden states** —
never measured directly, only *inferred* from the sequence of box measurements. So
$\dim(\mathbf z)=4 < \dim(\mathbf x)=8$. This gap (8 states, 4 measurements) is the
whole reason a filter is needed: it must estimate the unobserved velocities from
positions over time.

---

## 2. Every matrix in `kalman_filter.py` (task 1)

Let $\mathbf I_4$ be the $4\times4$ identity, $\mathbf 0_4$ the $4\times4$ zero block.

### 2.1 Motion / state-transition matrix $\mathbf F$ (`_motion_mat`, $8\times8$)

$$
\mathbf F=\begin{bmatrix}\mathbf I_4 & \Delta t\,\mathbf I_4\\[2pt]\mathbf 0_4 & \mathbf I_4\end{bmatrix}
=\begin{bmatrix}
1&0&0&0&1&0&0&0\\
0&1&0&0&0&1&0&0\\
0&0&1&0&0&0&1&0\\
0&0&0&1&0&0&0&1\\
0&0&0&0&1&0&0&0\\
0&0&0&0&0&1&0&0\\
0&0&0&0&0&0&1&0\\
0&0&0&0&0&0&0&1
\end{bmatrix}
$$

It encodes "new position = old position + velocity·$\Delta t$; velocity unchanged."
Built in code by starting from $\mathbf I_8$ and setting $\mathbf F[i,\,4+i]=\Delta t$
for $i=0,1,2,3$.

### 2.2 Observation matrix $\mathbf H$ (`_update_mat`, $4\times8$)

$$
\mathbf H=\big[\;\mathbf I_4\;\big|\;\mathbf 0_4\;\big]=
\begin{bmatrix}
1&0&0&0&0&0&0&0\\
0&1&0&0&0&0&0&0\\
0&0&1&0&0&0&0&0\\
0&0&0&1&0&0&0&0
\end{bmatrix}
$$

It **selects the first four states** (the box) and discards the velocities:
$\mathbf H\mathbf x = (c_x,c_y,a,h)$. The observation model is therefore **linear**
and trivial — this fact is central to the EKF discussion (§10).

### 2.3 Process-noise covariance $\mathbf Q$ (`motion_cov`, $8\times8$)

Diagonal, **height-scaled**. With $s_p=\tfrac1{20}$ (`_std_weight_position`),
$s_v=\tfrac1{160}$ (`_std_weight_velocity`), and $h=$ current height estimate
($\texttt{mean[3]}$):

$$
\boldsymbol\sigma_Q=\big[\,s_p h,\; s_p h,\; 10^{-2},\; s_p h,\;\; s_v h,\; s_v h,\; 10^{-5},\; s_v h\,\big],\qquad
\mathbf Q=\operatorname{diag}(\boldsymbol\sigma_Q^{\,2}).
$$

Numerically $s_p h=h/20$, $s_v h=h/160$. The aspect-ratio terms are **fixed
constants** ($10^{-2}$ for position-a, $10^{-5}$ for velocity-a), not scaled by $h$.

### 2.4 Measurement-noise covariance $\mathbf R$ (`innovation_cov`, $4\times4$)

Diagonal, height-scaled, used inside `project`:

$$
\boldsymbol\sigma_R=\big[\,s_p h,\; s_p h,\; 10^{-1},\; s_p h\,\big],\qquad
\mathbf R=\operatorname{diag}(\boldsymbol\sigma_R^{\,2}).
$$

Note the aspect-ratio **measurement** std is $10^{-1}$, **ten times larger** than the
aspect **process** std $10^{-2}$. Consequence: the filter trusts its *predicted*
aspect ratio more than the *measured* one, so $a$ is heavily smoothed.

### 2.5 State covariance $\mathbf P$ (`covariance`, $8\times8$)

The estimate's uncertainty. Symmetric positive-definite. Partition into $4\times4$
blocks:

$$
\mathbf P=\begin{bmatrix}\mathbf P_{pp}&\mathbf P_{pv}\\ \mathbf P_{vp}&\mathbf P_{vv}\end{bmatrix},
$$

$\mathbf P_{pp}$ = position uncertainty, $\mathbf P_{vv}$ = velocity uncertainty,
$\mathbf P_{pv}=\mathbf P_{vp}^{\mathsf T}$ = position–velocity correlation.

### 2.6 Initial covariance $\mathbf P_0$ (`initiate`, $8\times8$)

Diagonal:

$$
\boldsymbol\sigma_0=\big[\,2s_p h,\;2s_p h,\;10^{-2},\;2s_p h,\;\;10 s_v h,\;10 s_v h,\;10^{-5},\;10 s_v h\,\big],\quad
\mathbf P_0=\operatorname{diag}(\boldsymbol\sigma_0^{\,2}).
$$

With $2s_p=\tfrac1{10}$ and $10 s_v=\tfrac1{16}$: position std $=h/10$, velocity std
$=h/16$. Velocities start with **large** uncertainty (we have no velocity info from a
single detection), so the first few updates pull them in quickly.

### 2.7 Innovation covariance $\mathbf S$ (`projected_cov`, $4\times4$)

$\mathbf S=\mathbf H\mathbf P^-\mathbf H^{\mathsf T}+\mathbf R$. Because
$\mathbf H=[\mathbf I_4\,|\,\mathbf 0]$ this **simplifies** to

$$
\boxed{\;\mathbf S=\mathbf P^-_{pp}+\mathbf R\;}
$$

— just the predicted **position block** plus measurement noise.

### 2.8 Kalman gain $\mathbf K$ (`kalman_gain`, $8\times4$)

$\mathbf K=\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1}$. Again using the simple
$\mathbf H$, $\mathbf P^-\mathbf H^{\mathsf T}=\big[\mathbf P^-_{pp};\,\mathbf P^-_{vp}\big]$
(its first four columns), so

$$
\mathbf K=\begin{bmatrix}\mathbf P^-_{pp}\,\mathbf S^{-1}\\[2pt]\mathbf P^-_{vp}\,\mathbf S^{-1}\end{bmatrix}
=\begin{bmatrix}\mathbf K_p\\ \mathbf K_v\end{bmatrix},\qquad
\mathbf K_p=\mathbf P^-_{pp}(\mathbf P^-_{pp}+\mathbf R)^{-1}.
$$

The top block $\mathbf K_p$ corrects **position**, the bottom block $\mathbf K_v$
corrects **velocity** — velocity is corrected through its *correlation* with position
($\mathbf P^-_{vp}$). Computed in code without an explicit inverse: a Cholesky
factorization of $\mathbf S$ (`cho_factor`) followed by `cho_solve`.

---

## 3. Initialization (`initiate`)

From one measurement $\mathbf z=(c_x,c_y,a,h)$:

$$
\mathbf x^+_0=\big[\,c_x,c_y,a,h,\;0,0,0,0\,\big]^{\mathsf T},\qquad
\mathbf P^+_0=\operatorname{diag}(\boldsymbol\sigma_0^{\,2})\ \text{(§2.6)} .
$$

Velocities are seeded to **zero mean** with **large variance** — the model admits "I
don't know the velocity yet."

---

## 4. Prediction step — derivation (task 4)

The constant-velocity dynamics with process noise $\mathbf w_k\sim\mathcal N(\mathbf 0,\mathbf Q)$:

$$
\mathbf x_k=\mathbf F\,\mathbf x_{k-1}+\mathbf w_k .
$$

Taking expectation and using independence of $\mathbf w_k$:

**Mean (a priori):**
$$
\boxed{\;\mathbf x^-_k=\mathbf F\,\mathbf x^+_{k-1}\;}
$$

Component-wise (with $\Delta t=1$):
$$
c_x^-=c_x+\dot c_x,\quad c_y^-=c_y+\dot c_y,\quad a^-=a+\dot a,\quad h^-=h+\dot h,
$$
$$
\dot c_x^-=\dot c_x,\quad \dot c_y^-=\dot c_y,\quad \dot a^-=\dot a,\quad \dot h^-=\dot h .
$$

**Covariance (a priori):** from $\operatorname{Cov}(\mathbf F\mathbf x+\mathbf w)=\mathbf F\operatorname{Cov}(\mathbf x)\mathbf F^{\mathsf T}+\mathbf Q$,

$$
\boxed{\;\mathbf P^-_k=\mathbf F\,\mathbf P^+_{k-1}\,\mathbf F^{\mathsf T}+\mathbf Q\;}
$$

> Implementation note: the code writes the mean update as
> $\texttt{mean}\cdot\mathbf F^{\mathsf T}$ (row-vector convention), which is
> algebraically identical to $\mathbf F\,\mathbf x$ for a vector.

### 4.1 Block expansion (this is the heart of uncertainty propagation, §7)

With $\mathbf F=\begin{bmatrix}\mathbf I&\mathbf I\\ \mathbf 0&\mathbf I\end{bmatrix}$
($\Delta t=1$) and $\mathbf P^+=\begin{bmatrix}\mathbf P_{pp}&\mathbf P_{pv}\\ \mathbf P_{vp}&\mathbf P_{vv}\end{bmatrix}$:

$$
\mathbf F\mathbf P^+\mathbf F^{\mathsf T}=
\begin{bmatrix}
\mathbf P_{pp}+\mathbf P_{pv}+\mathbf P_{vp}+\mathbf P_{vv} & \mathbf P_{pv}+\mathbf P_{vv}\\[4pt]
\mathbf P_{vp}+\mathbf P_{vv} & \mathbf P_{vv}
\end{bmatrix}
$$

then add $\mathbf Q$ on the diagonal blocks. Reading the blocks:

- **Position uncertainty grows:** $\mathbf P^-_{pp}=\mathbf P_{pp}+\mathbf P_{pv}+\mathbf P_{vp}+\mathbf P_{vv}+\mathbf Q_{pp}$ — it inherits the **velocity** uncertainty $\mathbf P_{vv}$ and the cross terms. Uncertain velocity ⇒ rapidly growing position uncertainty.
- **Velocity uncertainty** only grows by its own process noise: $\mathbf P^-_{vv}=\mathbf P_{vv}+\mathbf Q_{vv}$.
- **New position–velocity correlation** $\mathbf P^-_{pv}=\mathbf P_{pv}+\mathbf P_{vv}$ — prediction *couples* position to velocity even if they started uncorrelated.

---

## 5. Update step — derivation (task 5)

A new measurement $\mathbf z_k=\mathbf H\mathbf x_k+\mathbf v_k$,
$\mathbf v_k\sim\mathcal N(\mathbf 0,\mathbf R)$.

**Step 1 — project state to measurement space** (`project`):
$$
\hat{\mathbf z}_k=\mathbf H\,\mathbf x^-_k=(c_x^-,c_y^-,a^-,h^-),\qquad
\mathbf S_k=\mathbf H\,\mathbf P^-_k\,\mathbf H^{\mathsf T}+\mathbf R=\mathbf P^-_{pp}+\mathbf R .
$$

**Step 2 — innovation (measurement residual):**
$$
\boxed{\;\mathbf y_k=\mathbf z_k-\hat{\mathbf z}_k=\mathbf z_k-\mathbf H\mathbf x^-_k\;}
$$

**Step 3 — Kalman gain** (optimal: minimizes posterior trace of $\mathbf P$):
$$
\boxed{\;\mathbf K_k=\mathbf P^-_k\mathbf H^{\mathsf T}\mathbf S_k^{-1}\;}
$$
Solved stably via Cholesky: $\mathbf S_k=\mathbf L\mathbf L^{\mathsf T}$, then
$\mathbf K_k^{\mathsf T}$ from two triangular solves (`cho_solve`) — no explicit
$\mathbf S^{-1}$.

**Step 4 — corrected mean (a posteriori):**
$$
\boxed{\;\mathbf x^+_k=\mathbf x^-_k+\mathbf K_k\,\mathbf y_k\;}
$$

**Step 5 — corrected covariance:** code uses
$$
\mathbf P^+_k=\mathbf P^-_k-\mathbf K_k\,\mathbf S_k\,\mathbf K_k^{\mathsf T},
$$
which is **algebraically identical** to the standard form. Proof: with
$\mathbf K=\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1}$,
$$
\mathbf K\mathbf S\mathbf K^{\mathsf T}
=\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1}\mathbf S\,\mathbf S^{-\mathsf T}\mathbf H\mathbf P^-
=\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1}\mathbf H\mathbf P^-=\mathbf K\mathbf H\mathbf P^-,
$$
so $\;\mathbf P^+_k=\mathbf P^-_k-\mathbf K_k\mathbf H\mathbf P^-_k=(\mathbf I-\mathbf K_k\mathbf H)\mathbf P^-_k.$ ∎

### 5.1 Mahalanobis gating (`gating_distance`)

For candidate measurement $\mathbf z$ the squared Mahalanobis distance to the
predicted box is
$$
d^2=\mathbf y^{\mathsf T}\mathbf S^{-1}\mathbf y,\qquad \mathbf y=\mathbf z-\mathbf H\mathbf x^- ,
$$
computed with a triangular solve on $\operatorname{chol}(\mathbf S)$. It is compared
against the $\chi^2$ 0.95 quantile `chi2inv95[4]`$=9.4877$ (4 DOF). *(Used by
`matching.fuse_motion`/`gate_cost_matrix`; the default BYTE path uses IoU+`fuse_score`
instead, so gating is not on the core baseline path.)*

---

## 6. Every covariance matrix, in one place (task 6)

| Symbol | Code | Size | Meaning | When set |
|---|---|---|---|---|
| $\mathbf P_0$ | `initiate` return | 8×8 | Initial state uncertainty (big velocity variance) | track birth |
| $\mathbf P^-$ | `covariance` after `predict` | 8×8 | A priori (predicted) state uncertainty | each predict |
| $\mathbf P^+$ | `covariance` after `update` | 8×8 | A posteriori (corrected) state uncertainty | each update |
| $\mathbf Q$ | `motion_cov` | 8×8 | Process noise — trust in the const-vel model | each predict |
| $\mathbf R$ | `innovation_cov` | 4×4 | Measurement noise — trust in the detector | each project/update |
| $\mathbf S$ | `projected_cov` | 4×4 | Innovation covariance $=\mathbf P^-_{pp}+\mathbf R$ | each update/gating |

Intuition: $\mathbf Q$ vs $\mathbf R$ sets the **smoothing/responsiveness** trade-off.
Large $\mathbf R$ (distrust detections) ⇒ small gain ⇒ heavy smoothing, sluggish.
Large $\mathbf Q$ (distrust model) ⇒ large gain ⇒ snappy, noisy. Here both scale with
box height $h$ so a far-away (small) car is filtered tighter in absolute pixels than a
near (large) one — uncertainty is **scale-relative**.

---

## 7. How uncertainty propagates (task 7)

One full cycle, tracing $\mathbf P$:

```
            predict                         update
 P^+_{k-1}  ───────►  P^-_k = F P^+ Fᵀ + Q  ───────►  P^+_k = (I − K H) P^-_k
  (smaller)            (LARGER: §4.1)                   (smaller again)
```

1. **Predict inflates uncertainty.** §4.1 shows position variance absorbs velocity
   variance plus $\mathbf Q$. Without measurements, $\mathbf P_{pp}$ grows roughly
   quadratically in the number of coasting frames (velocity variance feeds position
   each step), which is exactly why a long-lost track's predicted box becomes
   unreliable — and why `max_time_lost` exists.
2. **Update deflates uncertainty.** The factor $(\mathbf I-\mathbf K\mathbf H)$
   contracts $\mathbf P$ along the measured directions, by an amount governed by the
   gain $\mathbf K=\mathbf P^-_{pp}(\mathbf P^-_{pp}+\mathbf R)^{-1}$:
   - if $\mathbf P^-_{pp}\gg\mathbf R$ (state very uncertain) ⇒ $\mathbf K_p\to\mathbf I$ ⇒ snap to measurement;
   - if $\mathbf P^-_{pp}\ll\mathbf R$ (state confident) ⇒ $\mathbf K_p\to\mathbf 0$ ⇒ ignore measurement.
3. **Velocity is observed indirectly.** Velocities have no row in $\mathbf H$; they are
   corrected solely through the off-diagonal $\mathbf P^-_{vp}$ (the bottom block of
   $\mathbf K$). If position and velocity were uncorrelated, a position measurement
   could not refine velocity — but prediction (§4.1) *creates* that correlation, so
   each update sharpens the velocity estimate.

> Practical tweak in `STrack.predict`/`multi_predict`: for a track **not** in state
> `Tracked` (i.e. Lost), the height-velocity $\dot h$ (`mean[7]`) is forced to $0$
> before predicting, so a coasting box does not grow/shrink. This is a deliberate
> deviation from pure constant velocity to stabilize lost-track boxes.

---

## 8. Why constant velocity is assumed (task 8)

1. **Frame-to-frame linearity.** At 10–30 fps the inter-frame displacement of a car
   or pedestrian is small and well approximated by a straight, constant-speed segment;
   acceleration over $\Delta t=1$ frame is second-order and folded into $\mathbf Q$.
2. **Keeps the model linear ⇒ the (linear) Kalman filter is exactly optimal** under
   Gaussian noise, with closed-form, cheap updates (no Jacobians, no iteration). For
   thousands of boxes per second this matters.
3. **Minimal observability needs.** A constant-velocity model needs only position
   measurements to become fully observable (velocity is recovered from differences);
   higher-order models need more data to pin down.
4. **No control input / ego-motion model.** ByteTrack is detector-agnostic and has no
   access to vehicle dynamics or camera motion, so the simplest unforced model is the
   pragmatic default. Unmodeled effects (turns, acceleration, camera shake) are
   absorbed as process noise $\mathbf Q$.

Limitation (motivating the EKF): a **turning vehicle** violates constant velocity in
$(c_x,c_y)$ — the true trajectory is curved, while the model propagates a straight
line. The filter compensates only reactively (via $\mathbf Q$ and the next update),
causing lag on curves. This is the concrete weakness an EKF with a curved-motion model
can address.

---

## 9. Every place `KalmanFilter` is called (task 9)

| # | Call site | KF method | Math role |
|---|---|---|---|
| 1 | `STrack.shared_kalman = KalmanFilter()` — `byte_tracker.py:14` | construct | one shared filter object for the **batched** predict |
| 2 | `BYTETracker.__init__` — `byte_tracker.py:157` | construct | the tracker's working filter, passed to `activate` |
| 3 | `STrack.activate` — `byte_tracker.py:49` | `initiate` | $\mathbf x_0,\mathbf P_0$ from first detection (§3) |
| 4 | `STrack.predict` — `byte_tracker.py:30` | `predict` | single-track time update (§4) |
| 5 | `STrack.multi_predict` — `byte_tracker.py:40` | `multi_predict` | vectorized §4 over all pooled tracks (the path the tracker actually uses each frame) |
| 6 | `STrack.update` — `byte_tracker.py:83` | `update` | correction for a matched **Tracked** track (§5) |
| 7 | `STrack.re_activate` — `byte_tracker.py:60` | `update` | correction when a **Lost** track is re-found (§5) |
| – | inside `update` — `kalman_filter.py:214` | `project` | computes $\hat{\mathbf z},\mathbf S$ (§5 step 1) |
| – | inside `gating_distance` — `kalman_filter.py:254` | `project` | for the Mahalanobis distance (§5.1) |

Per frame the tracker runs **one** `multi_predict` (#5), then **one `update` per
matched track** (#6/#7), and **one `initiate` per new track** (#3).

---

## 10. What must change for an Extended Kalman Filter (task 10)

The EKF replaces the **linear** maps $\mathbf F,\mathbf H$ with **nonlinear**
functions $f(\cdot),h(\cdot)$ and linearizes them on the fly via Jacobians evaluated at
the current estimate.

### 10.1 The general EKF equations (what the code would become)

Predict:
$$
\mathbf x^-_k=f(\mathbf x^+_{k-1}),\qquad
\mathbf P^-_k=\mathbf F_k\,\mathbf P^+_{k-1}\,\mathbf F_k^{\mathsf T}+\mathbf Q,\quad
\mathbf F_k=\left.\frac{\partial f}{\partial \mathbf x}\right|_{\mathbf x^+_{k-1}} .
$$
Update:
$$
\mathbf y_k=\mathbf z_k-h(\mathbf x^-_k),\quad
\mathbf S_k=\mathbf H_k\mathbf P^-_k\mathbf H_k^{\mathsf T}+\mathbf R,\quad
\mathbf H_k=\left.\frac{\partial h}{\partial \mathbf x}\right|_{\mathbf x^-_k},
$$
$$
\mathbf K_k=\mathbf P^-_k\mathbf H_k^{\mathsf T}\mathbf S_k^{-1},\quad
\mathbf x^+_k=\mathbf x^-_k+\mathbf K_k\mathbf y_k,\quad
\mathbf P^+_k=(\mathbf I-\mathbf K_k\mathbf H_k)\mathbf P^-_k .
$$

The **structure is identical** to §4–§5; only $\mathbf F\!\to\!\mathbf F_k$,
$\mathbf H\!\to\!\mathbf H_k$, and the mean updates use $f,h$ instead of matrix
products.

### 10.2 What actually changes in *this* project

- **Observation stays linear.** ByteTrack measures the box directly,
  $h(\mathbf x)=\mathbf H\mathbf x=(c_x,c_y,a,h)$, which is already linear, so
  $\mathbf H_k=\mathbf H=[\mathbf I_4|\mathbf 0]$ is **constant** — *no observation
  Jacobian work is needed* unless you change what is measured (e.g. observe corners,
  or fuse a different sensor). **The EKF here is about the MOTION model, not the
  measurement model.**
- **Motion becomes nonlinear** if we adopt, e.g., a **constant turn-rate** model
  (CTRV/CTRA) suited to turning vehicles. The state would gain heading $\theta$ and
  turn rate $\omega$:
  $$
  \mathbf x=[\,c_x,c_y,a,h,\;v,\;\theta,\;\omega,\dots\,],\qquad
  \begin{aligned}
  c_x^- &= c_x+\tfrac{v}{\omega}\big(\sin(\theta+\omega\Delta t)-\sin\theta\big)\\
  c_y^- &= c_y+\tfrac{v}{\omega}\big(\cos\theta-\cos(\theta+\omega\Delta t)\big)\\
  \theta^-&=\theta+\omega\Delta t,\ \dots
  \end{aligned}
  $$
  These $\sin/\cos$ terms are nonlinear ⇒ $\mathbf F_k=\partial f/\partial\mathbf x$ is
  state-dependent and must be recomputed every predict.

### 10.3 Concrete change list in `kalman_filter.py`

| Function | Change needed |
|---|---|
| state layout / `initiate` | if new states ($\theta,\omega,v$) are added, redefine $\mathbf x$, $\mathbf P_0$, and the $\boldsymbol\sigma_0$ vector |
| `predict` | replace $\mathbf x^-=\mathbf F\mathbf x$ with $\mathbf x^-=f(\mathbf x)$; replace constant $\mathbf F$ with the **Jacobian** $\mathbf F_k$ in $\mathbf P^-=\mathbf F_k\mathbf P\mathbf F_k^{\mathsf T}+\mathbf Q$; resize/retune $\mathbf Q$ |
| `multi_predict` | same as `predict`, vectorized (and the height-velocity-zeroing trick must be re-expressed for the new state) |
| `project` | only if the **measurement** model changes; for box-direct observation it stays as is |
| `update` | innovation becomes $\mathbf z-h(\mathbf x^-)$; gain uses $\mathbf H_k$ — unchanged if observation stays linear |
| `gating_distance` | uses $\mathbf H_k$; unchanged if observation stays linear |

### 10.4 What does NOT change

- `BYTETracker.update` association logic, the two-stage BYTE matching, IoU cost in
  `matching.py`, track lifecycle (New/Tracked/Lost/Removed), and the
  `initiate/predict/multi_predict/update/project/gating_distance` **interface**
  contract. As long as that interface is preserved, the EKF is a **drop-in**
  replacement and the tracker code is untouched.
- **Caveat:** `STrack` reads `mean[:4]` as $(c_x,c_y,a,h)$ and zeroes `mean[7]`
  ($\dot h$) for lost tracks. If the EKF **reorders or extends** the state vector,
  those two index assumptions in `byte_tracker.py` must be revisited (they are the
  only tracker-side couplings to the state layout).

### 10.5 Caveats of the EKF itself

- It is **no longer optimal** — linearization discards higher-order terms; large
  $\Delta t$ or sharp turns increase linearization error (an **Unscented KF** avoids
  Jacobians if nonlinearity is strong, but EKF is the requested route).
- $\mathbf Q,\mathbf R$ generally need **re-tuning** for the new state/units, and
  $\omega\to0$ (straight motion) is a removable singularity in CTRV that needs a
  small-angle fallback.

---

## 11. One-line summary

ByteTrack uses a textbook **8-state constant-velocity linear Kalman filter** with a
**trivial linear box observation** ($\mathbf H=[\mathbf I_4|\mathbf 0]$), height-scaled
diagonal $\mathbf Q,\mathbf R$, and the standard predict
($\mathbf x^-=\mathbf F\mathbf x,\ \mathbf P^-=\mathbf F\mathbf P\mathbf F^{\mathsf T}+\mathbf Q$)
/ update ($\mathbf K=\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1}$, etc.) recursion.
Extending to an EKF means swapping the **motion** model for a nonlinear one and using
its Jacobian — the linear **observation** and the entire tracker around it can stay
exactly as they are.
