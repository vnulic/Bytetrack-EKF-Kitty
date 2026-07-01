# CTRV EKF — Parameter Tuning Plan (Phase 1)

> Scope: identify the parameters that materially affect tracking quality, explain the
> mechanism, and define a **small but meaningful** search space. No tracker logic is
> changed; tuning is done over an explicit, configurable set of filter constants whose
> defaults reproduce the validated M2.2 run exactly.

## 1. The five tunable parameters

State (Layout B): `x = [cx, cy, a, h, v, θ, ω, va, vh]`, `dt = 1 frame`.
All five live in `CTRVExtendedKalmanFilter` — two in the process-noise `Q`
(`_process_noise`) and three in the cold-start prior (`initiate`).

| # | Parameter | Symbol | Where | Default | Role |
|---|-----------|--------|-------|---------|------|
| 1 | process noise — accel | `std_acc_weight` (σ_a) | `Q` via `sa = σ_a·h` | `1/20 = 0.05` | longitudinal accel std (height-scaled, px/frame²); drives `Q` on `[cx,cy,v]` |
| 2 | process noise — yaw rate | `std_yaw` (σ_ω) | `Q` via `sw = σ_ω` | `1e-1` | yaw-accel std (rad/frame²); drives `Q` on `[θ,ω]` |
| 3 | initial cov of `v` | `init_v_weight` (k_v) | `initiate`: `std_v = k_v·(1/160)·h` | `10` → `std_v = h/16` | cold-start speed uncertainty |
| 4 | initial cov of `θ` | `init_std_theta` (σ_θ0) | `initiate` | `π` | cold-start heading uncertainty |
| 5 | initial cov of `ω` | `init_std_omega` (σ_ω0) | `initiate` | `1.0` | cold-start yaw-rate uncertainty |

## 2. Influence analysis (mechanism → expected effect)

**Diagnostic anchor (from M2.2 validation):** the untuned filter produced
`max|ω| ≈ 5.8 rad/frame` (≈ 332°/frame) versus a real KITTI scale of
`~0.05 rad/frame`. The filter is **over-fitting measurement noise into ω**, which then
drives the large covariance growth and fast off-screen coasting. The root cause is the
ω sub-system being too loosely constrained at **two** points: the cold-start prior `σ_ω0`
and the process noise `σ_ω`. These are therefore the two highest-leverage knobs.

| Rank | Parameter | Why it matters | Direction of fix |
|------|-----------|----------------|------------------|
| **High** | `std_yaw` (σ_ω) | larger → ω may swing freely each frame → overfits noise → ω explosion, covariance blow-up. Smaller → ω changes slowly → behaviour approaches CV, stable headings. | **decrease** from 1e-1 |
| **High** | `init_std_omega` (σ_ω0) | a large prior lets the *first* few updates inject a spurious ω that the rest of the track then propagates. Default `1.0` ≫ physical. | **decrease** from 1.0 |
| **Medium** | `std_acc_weight` (σ_a) | governs how fast `v` tracks real accel/decel. Too small → laggy on braking/launch (FN at speed changes); too large → jittery velocity, weaker coasting through occlusion. | tune around 0.05 |
| **Low–Med** | `init_v_weight` (k_v) | sets warm-up speed: how many frames before `v` locks onto true speed from the `v=0` seed. Affects only the first 1–3 frames of each track. | tune around 10 |
| **Low** | `init_std_theta` (σ_θ0) | `π` already encodes "heading fully unknown"; reducing it only helps if a motion prior existed (it doesn't at frame 1). Expected small effect. | confirm `π` is fine |

**Coupling:** `std_yaw` × `init_std_omega` jointly define the ω regime and must be searched
together (a tight prior is wasted if `Q` re-inflates ω immediately, and vice-versa). The
other three are approximately separable and are refined by coordinate search.

## 3. Search space (staged — small but meaningful)

Detections are independent of tracker parameters, so YOLOX is run **once per sequence**
and cached; every parameter set is then a cheap tracker pass over cached detections. This
makes a staged grid affordable while staying small.

**Stage A — primary 2-D grid (the ω regime), others at default:** 4×4 = **16 sets**
- `std_yaw` ∈ {1e-3, 1e-2, 3e-2, 1e-1}   (1e-1 = current default, upper end)
- `init_std_omega` ∈ {0.01, 0.05, 0.2, 1.0}   (1.0 = current default, upper end)

**Stage B — coordinate refinement around Stage-A winner:** 3 + 3 = **6 sets**
- `std_acc_weight` ∈ {0.025, 0.05, 0.1}   (0.05 = default, middle)
- `init_v_weight` ∈ {5, 10, 20}   (10 = default, middle)

**Stage C — sanity check (low-leverage):** **1 set**
- `init_std_theta` ∈ {π/2}  vs default `π` (confirm ≈ no effect)

Plus the **default set** as the baseline reference (= the M2.2 config). Total ≈ **24**
distinct CTRV configs, each evaluated on sequences **0000–0004**.

## 4. Selection criterion (Phase 2)

Primary: **IDF1** (association quality — the metric CTRV is meant to improve via better
motion prediction through gaps/turns). Tie-break / guardrails: **MOTA** must not regress
materially, and **ID switches** minimised. Aggregate across 0000–0004 (concatenated /
sequence-averaged, reported both ways). The selected set advances to the Phase-3 benchmark.
