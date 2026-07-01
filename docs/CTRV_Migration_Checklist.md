# CTRV Migration Review & Checklist (no implementation)

> Goal: find **every** place in ByteTrack that assumes the current 8-state layout, decide
> whether each survives the CTRV state, and give the **minimum** change. The headline
> finding: the cost of CTRV depends almost entirely on **one design choice — the order of
> the state vector.**

## State layouts under comparison

| idx | Current (linear) | Layout A — design-doc CTRV | **Layout B — "box-first" CTRV (recommended)** |
|---|---|---|---|
| 0 | cx | cx | cx |
| 1 | cy | cy | cy |
| 2 | a (w/h) | v (speed) | **a** |
| 3 | h | θ (heading) | **h** |
| 4 | vx | ω (yaw rate) | v |
| 5 | vy | a | θ |
| 6 | va | h | ω |
| 7 | vh | ȧ | ȧ |
| 8 | — | ḣ | ḣ |

**The invariant that ByteTrack silently relies on:** *the box `(cx, cy, a, h)` lives in
`mean[:4]`, with index 3 = height.* Layout A breaks it; **Layout B preserves it.** Keep
this in mind for every row below.

---

## Master checklist — every layout-dependent occurrence

Legend: ✅ holds unchanged · ⚠ needs change · 🔵 holds *if* `tlwh` is correct.

### `STrack` / `byte_tracker.py`

| # | Loc | Code | Assumption | Layout A | Layout B | Minimum modification |
|---|---|---|---|---|---|---|
| 1 | `:14` | `shared_kalman = KalmanFilter()` | the shared filter is the 8-state linear KF | ⚠ | ⚠ | Point to the **CTRV `ExtendedKalmanFilter`** instance. Do it by **runtime injection** (`STrack.shared_kalman = CTRV_EKF()`), as in M1 — *no source edit*. Not an indexing bug. |
| 2 | `:18` | `self._tlwh = np.asarray(tlwh, float)` | stores the raw 4-vector **detection box**, not state | ✅ | ✅ | none |
| 3 | `:20` | `self.mean, self.covariance = None, None` | mean/cov are opaque arrays of filter-defined dim | ✅ | ✅ | none (9-vec / 9×9 flow through unchanged) |
| 4 | `:27,29` | `mean_state = self.mean.copy(); if state≠Tracked: mean_state[7]=0` (`predict`) | **index 7 = height-velocity `vh`**; zeroed to stop a *lost* box growing | ⚠ idx7=ȧ | ⚠ idx7=ȧ | The "height rate" moves to **index 8** in *both* CTRV layouts. Change `[7]=0` → `[8]=0` (faithful), or zero both size rates `{7,8}` (CTRV analog of "freeze size while coasting"). *Note `predict()` is not on the live path — `multi_predict` is — but fix both for consistency.* |
| 5 | `:35,39,40` | `multi_mean=np.asarray([st.mean.copy()…]); if state≠Tracked: multi_mean[i][7]=0; shared_kalman.multi_predict(…)` | (a) all means equal length; (b) **idx7 = vh**; (c) shared filter does the batched predict | ⚠ | ⚠ | Same index fix as #4 (`[7]`→`[8]`/`{7,8}`). (a) holds *iff all tracks are CTRV* (don't mix dims). (c) requires the CTRV EKF's vectorized nonlinear `multi_predict` (Milestone-2, filter-internal). |
| 6 | `:45-57` | `activate`: `initiate(self.tlwh_to_xyah(self._tlwh))` | `initiate` receives a **4-vector measurement**, builds the state itself; no indexing here | ✅ | ✅ | none in STrack. (CTRV `initiate` must seed v,θ,ω with large variance — filter-internal.) |
| 7 | `:59-69` | `re_activate`: `update(self.mean, self.covariance, tlwh_to_xyah(new.tlwh))` | `update` gets full state + 4-measurement; no indexing | ✅ | ✅ | none in STrack (CTRV `update` uses H — filter-internal) |
| 8 | `:71-88` | `update`: `update(self.mean, …, tlwh_to_xyah(new_tlwh))` | same as #7 | ✅ | ✅ | none |
| 9 | `:92-101` | `tlwh`: `ret=self.mean[:4].copy(); ret[2]*=ret[3]; ret[:2]-=ret[2:]/2` | **`mean[:4]=(cx,cy,a,h)`, idx2=a, idx3=h** | ❌ **breaks** (gets cx,cy,v,θ) | ✅ **holds** | **Layout A:** rewrite to read `cx=mean[0],cy=mean[1],a=mean[5],h=mean[6]` (the single biggest edit). **Layout B:** *no change.* |
| 10 | `:103-111` | `tlbr`: `ret=self.tlwh.copy(); ret[2:]+=ret[:2]` | operates on box via `tlwh` | 🔵 | 🔵 | none (correct once `tlwh` is correct) |
| 11 | `:113-122` | `tlwh_to_xyah` (static) | pure box↔box math on a 4-vec | ✅ | ✅ | none |
| 12 | `:124-125` | `to_xyah`: `tlwh_to_xyah(self.tlwh)` | derives measurement from box via `tlwh` | 🔵 | 🔵 | none (correct once `tlwh` is correct) |
| 13 | `:127-139` | `tlbr_to_tlwh`, `tlwh_to_tlbr` (static) | pure 4-vec box conversions | ✅ | ✅ | none |
| 14 | `__repr__` | uses ids/frames only | no state indexing | ✅ | ✅ | none |

### `BYTETracker` / `byte_tracker.py`

| # | Loc | Code | Assumption | A | B | Minimum modification |
|---|---|---|---|---|---|---|
| 15 | `:157` | `self.kalman_filter = KalmanFilter()` | tracker's working filter is the 8-state KF | ⚠ | ⚠ | Point to CTRV EKF via **injection** (rebind `byte_tracker.KalmanFilter`), as in M1 — *no source edit; honors "don't modify BYTETracker".* |
| 16 | `:159-289` | `update(...)` body | uses `track.tlwh/tlbr/score/state` + `activate/update/…`; **no direct mean indexing** | 🔵 | 🔵 | none (works once `tlwh` is correct) |

### `matching.py`

| # | Loc | Code | Assumption | A | B | Minimum modification |
|---|---|---|---|---|---|---|
| 17 | `:93-94` | `iou_distance`: `track.tlbr` | box via `tlbr`→`tlwh` | 🔵 | 🔵 | none (correct once `tlwh` is correct) |
| 18 | `:113-114` | `v_iou_distance`: `track.pred_bbox` | needs a `pred_bbox` attr STrack never sets | n/a | n/a | none — **dead on the BYTE path** (uses `iou_distance`); ignore unless adopted later |
| 19 | `:144,157` | `det.to_xyah()` (gate/fuse_motion) | measurement from box | 🔵 | 🔵 | none |
| 20 | `:146-147,159-160` | `kf.gating_distance(track.mean, track.covariance, measurements, only_position[,metric])` | passes **whole** state+cov; no indexing. `only_position` path uses `mean[:2]=(cx,cy)` inside the filter | ✅* | ✅* | none in `matching.py`. *Not on the default BYTE path (it uses `fuse_score`). `(cx,cy)` is at idx[0,1] in every layout, so even `only_position` survives. The CTRV `gating_distance/project` must use the right H (filter-internal). |

---

## Filter-internal items (Milestone-2 EKF work, **not** ByteTrack edits)

These live in the new `ekf.py` CTRV class, listed so the layout choice is visible:

| Concern | Layout A | Layout B |
|---|---|---|
| Observation matrix **H** (selects cx,cy,a,h) | idx `[0,1,5,6]` (custom) | idx `[0,1,2,3]` → **same `[I₄∣0]` form as today** |
| Noise height-scaling (`_process_noise`/`_measurement_noise` use `mean[3]`) | idx3=θ → must rewrite to idx6 | idx3=h → **unchanged** |
| `gating_distance` `only_position` slice `mean[:2]` | `(cx,cy)` ✅ | `(cx,cy)` ✅ |
| Nonlinear `f`, Jacobian `F`, `initiate` priors (v,θ,ω), vectorized `multi_predict` | new (both) | new (both) |

---

## Verdict & recommended minimal change set

**Adopt Layout B (`[cx, cy, a, h, v, θ, ω, ȧ, ḣ]`).** It preserves the box-in-`mean[:4]`
invariant, so `tlwh`, `tlbr`, `to_xyah`, `iou_distance`, the entire `BYTETracker.update`
body, `matching.py`, the observation matrix form, and the height-index all keep working
**with zero edits.** Layout A would additionally force a rewrite of `tlwh` (item #9) and
the filter's H and noise indices.

With Layout B the **whole ByteTrack-side migration** is:

1. **Filter swap (no source edit):** `STrack.shared_kalman` and `byte_tracker.KalmanFilter`
   → the CTRV `ExtendedKalmanFilter` (runtime injection, exactly as validated in M1). *(items 1, 15)*
2. **Lost-track size-freeze index (the only indexing change):** in `STrack.predict` and
   `STrack.multi_predict`, `mean[...][7] = 0` → index **8** (height rate `ḣ`), or zero
   both size-rate indices `{7, 8}`. *(items 4, 5)* — choose one of:
   - **(a)** one-line source edit in each (clearest), or
   - **(b)** runtime method injection (`STrack.multi_predict = …`) to keep source untouched, or
   - **(c)** drop the freeze entirely (behavior change — lost boxes may drift in size).

Everything else is **filter-internal** (Milestone 2): write the CTRV `f`/`F`/`initiate`/
`process-noise`/vectorized `multi_predict`; `project`/`update`/`gating_distance` and `H`
keep the Milestone-1 form under Layout B.

## Risks / edge cases to watch

- **No mixed dimensions:** every live track must be CTRV (9-state) so `np.asarray([st.mean…])`
  in `multi_predict` stacks cleanly. Reset/recreate tracker state when switching filters.
- **Covariance size** 8×8→9×9 flows through untouched (no hard-coded sizes in ByteTrack).
- **`initiate` cold-start:** first detection gives no heading/speed → seed v=ω=0, θ arbitrary,
  with large variance; expect a 1–2 frame warm-up before CTRV curvature helps.
- **Item #9 is the canary:** if Layout A is ever chosen, `tlwh` is the must-fix; forgetting it
  silently corrupts every box, IoU, and the MOT output.
