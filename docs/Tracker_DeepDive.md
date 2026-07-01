# ByteTrack — `yolox/tracker/` Deep Reverse-Engineering

> **Scope:** the four files in `yolox/tracker/` **only**:
> `basetrack.py`, `byte_tracker.py`, `kalman_filter.py`, `matching.py`.
> Read-only analysis — no code generated, no files modified.
> Goal: enough detail to reimplement the tracker from scratch.
> Line numbers reference the cloned `ByteTrack/` tree.

---

## 0. Module map

```
yolox/tracker/
├── basetrack.py      TrackState (enum) + BaseTrack (abstract base, global id counter)
├── byte_tracker.py   STrack (tracklet) + BYTETracker (algorithm) + 3 pool helpers
├── kalman_filter.py  KalmanFilter (linear, constant-velocity, 8-D state)
└── matching.py       cost functions, gating, score fusion, linear_assignment (LAP-JV)
```

Dependency direction (who imports whom):

```
byte_tracker.py ──imports──► basetrack.py      (BaseTrack, TrackState)
byte_tracker.py ──imports──► kalman_filter.py  (KalmanFilter)
byte_tracker.py ──imports──► matching.py        (iou_distance, fuse_score, linear_assignment)
matching.py     ──imports──► kalman_filter.py  (chi2inv95, for gating helpers)
matching.py     ──imports──► cython_bbox, lap, scipy
```

---

## 1. Every class

### 1.1 `TrackState` — `basetrack.py:5`
A plain integer enum (4 constants), **not** a Python `Enum`:

| State | Value | Meaning |
|---|---|---|
| `New` | 0 | Object created from a detection, not yet confirmed |
| `Tracked` | 1 | Actively matched in the current frame |
| `Lost` | 2 | Temporarily unmatched, still predicted, eligible for recovery |
| `Removed` | 3 | Terminated (dead); never recovered |

### 1.2 `BaseTrack` — `basetrack.py:12`
Abstract base for any tracklet. Holds **class-level** and instance-level state and
the **global ID counter**.

- **Class attribute** `_count = 0` (`:13`) — shared across *all* tracks; the source
  of unique IDs.
- **Default instance attributes** (class-level defaults, `:15–28`): `track_id=0`,
  `is_activated=False`, `state=TrackState.New`, `history` (OrderedDict),
  `features=[]`, `curr_feature=None`, `score=0`, `start_frame=0`, `frame_id=0`,
  `time_since_update=0`, `location=(inf,inf)` (multi-camera, unused by ByteTrack).
- **Property** `end_frame` (`:30`) → returns `self.frame_id` (last frame the track
  was updated).
- **Static** `next_id()` (`:34`) → `_count += 1; return _count`. **The only place
  IDs are minted.**
- **Abstract** `activate`, `predict`, `update` (`:39–46`) → raise
  `NotImplementedError` (subclass must implement).
- **`mark_lost()`** (`:48`) → `state = Lost`.
- **`mark_removed()`** (`:51`) → `state = Removed`.

> Because `_count` is class-level, IDs are **monotonic and never reused** within a
> process; resetting between videos requires manually zeroing `BaseTrack._count`.

### 1.3 `STrack` — `byte_tracker.py:13` (extends `BaseTrack`)
One **tracklet**: a single tracked object across frames. Bridges raw detections
and the Kalman filter.

- **Class attribute** `shared_kalman = KalmanFilter()` (`:14`) — a single shared KF
  used **only** for the vectorized `multi_predict`.
- **Instance attributes** (set in `__init__`, `:15`):
  - `_tlwh` — the detection box in `(top-left x, y, w, h)` (the raw measurement).
  - `kalman_filter` — per-track reference to a KF (assigned at `activate`).
  - `mean` (8-vector) / `covariance` (8×8) — the KF state; `None` until activated.
  - `is_activated` (bool) — **confirmation flag** (drives output eligibility).
  - `score` (float), `tracklet_len` (int — consecutive tracked frames).
- **Methods:** see §2/§3.

### 1.4 `BYTETracker` — `byte_tracker.py:145`
The **algorithm/orchestrator**. Owns the three track pools and the per-frame
association logic. Not a subclass of anything.

- **State** (set in `__init__`, `:146`): `tracked_stracks`, `lost_stracks`,
  `removed_stracks` (lists of `STrack`); `frame_id=0`; `args`;
  `det_thresh = args.track_thresh + 0.1` (`:154` — birth threshold, stricter than
  matching); `buffer_size = frame_rate/30 · track_buffer` (`:155`);
  `max_time_lost = buffer_size` (`:156`); `kalman_filter = KalmanFilter()` (`:157`).
- **Method:** `update` — the whole pipeline (§2.4).

### 1.5 `KalmanFilter` — `kalman_filter.py:23`
A **linear, constant-velocity** Kalman filter on an 8-D state. See §6 for the math.

---

## 2. Every public function

### 2.1 `BaseTrack.next_id()` / `mark_lost()` / `mark_removed()` / `end_frame`
Covered in §1.2. These are the lifecycle primitives every track inherits.

### 2.2 `STrack` public methods

| Method | Line | What it does |
|---|---|---|
| `__init__(tlwh, score)` | 15 | Store raw box + score; KF state empty; `is_activated=False`. |
| `predict()` | 26 | Single-track KF predict; **zeroes vh (index 7) if state≠Tracked** before predicting. Calls `self.kalman_filter.predict`. |
| `multi_predict(stracks)` *(static)* | 32 | Batched KF predict for a list of tracks via `shared_kalman.multi_predict`; also zeroes index 7 for non-Tracked tracks. **This is what `BYTETracker.update` actually calls.** |
| `activate(kalman_filter, frame_id)` | 45 | **Birth.** Bind KF, mint `track_id` via `next_id()`, `KF.initiate` from the box, `tracklet_len=0`, `state=Tracked`. `is_activated=True` **only if frame_id==1**. Set `start_frame`. |
| `re_activate(new_track, frame_id, new_id=False)` | 59 | **Recovery from Lost.** `KF.update` with the new box, `tracklet_len=0`, `state=Tracked`, `is_activated=True`, refresh `score`; optional new id. |
| `update(new_track, frame_id)` | 71 | **Routine correction.** `tracklet_len += 1`, `KF.update` with the new box, `state=Tracked`, `is_activated=True`, refresh `score`. |
| `tlwh` *(property)* | 90 | Current box as `(tl x, y, w, h)` derived from `mean` (`w=a·h`); falls back to `_tlwh` if not yet activated. |
| `tlbr` *(property)* | 103 | `tlwh` → `(x1,y1,x2,y2)`. |
| `to_xyah()` | 124 | Current `tlwh` → KF measurement format `(cx,cy,a,h)`. |
| `tlwh_to_xyah` / `tlbr_to_tlwh` / `tlwh_to_tlbr` *(static)* | 113/127/134 | Pure coordinate conversions (§5). |
| `__repr__` | 141 | `OT_{id}_({start}-{end})`. |

### 2.3 `KalmanFilter` public methods (see §6 for equations)

| Method | Line | Role |
|---|---|---|
| `initiate(measurement)` | 55 | New track state from one box; velocities = 0; covariance from height-scaled stds. |
| `predict(mean, cov)` | 88 | Time update: `x⁻=Fx`, `P⁻=FPFᵀ+Q`. |
| `project(mean, cov)` | 126 | Map state → measurement space: `(Hx, HPHᵀ+R)`. |
| `multi_predict(mean, cov)` | 155 | Vectorized `predict` over N tracks (Nx8 / Nx8x8). |
| `update(mean, cov, measurement)` | 194 | Measurement update (Kalman gain via Cholesky solve). |
| `gating_distance(...)` | 228 | Squared Mahalanobis distance for gating (vs `chi2inv95`). *Not on the core path.* |

### 2.4 `BYTETracker.update(output_results, img_info, img_size)` — `byte_tracker.py:159`

The heart of the tracker. Step-by-step (with line anchors):

1. **`frame_id += 1`** (`:160`).
2. **Parse detections** (`:166–175`): accept either `[x1,y1,x2,y2,score]` (5 cols)
   or `[x1,y1,x2,y2,obj,cls]` (score = `obj·cls`). Rescale boxes from network input
   size back to image size by `scale = min(inp_h/img_h, inp_w/img_w)`.
3. **Score split** (`:177–185`):
   - `remain_inds = score > track_thresh` → **high** dets (`dets`, `scores_keep`).
   - `inds_second = (score > 0.1) & (score < track_thresh)` → **low** dets
     (`dets_second`, `scores_second`).
   - score ≤ 0.1 → discarded.
4. **Build high-score `STrack` objects** (`:187–192`).
5. **Partition existing tracked tracks** (`:195–201`): confirmed (`is_activated`)
   → `tracked_stracks`; unconfirmed → `unconfirmed`.
6. **Predict** (`:204–206`): `strack_pool = joint_stracks(tracked_stracks,
   lost_stracks)`; `STrack.multi_predict(strack_pool)` advances every pooled track.
7. **First association — high dets** (`:207–220`):
   `dists = iou_distance(strack_pool, detections)`;
   `fuse_score` unless `--mot20`;
   `matches,u_track,u_detection = linear_assignment(dists, match_thresh)`.
   For each match: if track is `Tracked` → `track.update` (refresh); else (it was
   `Lost`) → `track.re_activate` (recover, goes to `refind_stracks`).
8. **Second association — low dets** (`:222–241`):
   `r_tracked_stracks` = pooled tracks still unmatched **and** still `Tracked`;
   `dists = iou_distance(r_tracked_stracks, detections_second)`;
   `linear_assignment(dists, 0.5)`; matches → `update` / `re_activate`.
9. **Mark Lost** (`:243–247`): remaining unmatched `r_tracked_stracks` (still
   `Tracked`) → `mark_lost()` → `lost_stracks`.
10. **Unconfirmed handling** (`:249–261`): match `unconfirmed` against leftover high
    dets (`u_detection`) with `iou_distance`+`fuse_score`, `linear_assignment(0.7)`;
    matched → `update`; unmatched → `mark_removed()` → `removed_stracks`.
11. **Birth** (`:263–269`): for each leftover high det with `score ≥ det_thresh` →
    `track.activate(self.kalman_filter, frame_id)` (new id + KF init).
12. **Death** (`:270–274`): for each `lost_stracks` track with
    `frame_id − end_frame > max_time_lost` → `mark_removed()`.
13. **Rebuild pools** (`:278–285`): keep `Tracked`; merge in `activated` + `refind`;
    subtract from lost; extend lost/removed; `remove_duplicate_stracks`.
14. **Return** (`:287–289`): `[t for t in tracked_stracks if t.is_activated]`.

### 2.5 `matching.py` public functions

| Function | Line | Role |
|---|---|---|
| `linear_assignment(cost_matrix, thresh)` | 39 | Solve assignment via `lap.lapjv(extend_cost=True, cost_limit=thresh)`; return `(matches[k×2], unmatched_a, unmatched_b)`. Empty-safe. |
| `ious(atlbrs, btlbrs)` | 53 | Pairwise IoU via `cython_bbox.bbox_overlaps`. |
| `iou_distance(atracks, btracks)` | 73 | Cost = `1 − IoU` between track `tlbr`s and detection `tlbr`s. **The cost used in all three association stages.** |
| `v_iou_distance` | 93 | Variant using predicted boxes (`pred_bbox`); unused by core `update`. |
| `embedding_distance` | 113 | ReID cosine cost via `cdist`; for appearance-based variants (unused by core). |
| `gate_cost_matrix` / `fuse_motion` | 132/145 | Mahalanobis gating / motion fusion (use the KF); **not on the core path** (ByteTrack uses `fuse_score`). |
| `fuse_iou` | 159 | Fuse ReID sim with IoU sim (unused by core). |
| `fuse_score(cost_matrix, detections)` | 173 | Multiply IoU similarity by detection confidence: `cost = 1 − (1−cost)·score`. **Used in stages 1 and the unconfirmed stage.** |

---

## 3. Important private / helper functions

These are module-level helpers in `byte_tracker.py` (not class methods) that keep
the three pools consistent:

| Helper | Line | Role |
|---|---|---|
| `joint_stracks(a, b)` | 292 | Union of two track lists, **de-duplicated by `track_id`** (a wins). Used to build `strack_pool` and to merge activated/refind tracks back in. |
| `sub_stracks(a, b)` | 306 | Set difference `a − b` keyed by `track_id`. Removes recovered tracks from `lost_stracks`. |
| `remove_duplicate_stracks(a, b)` | 317 | Resolve near-duplicates between two pools: if `iou_distance < 0.15`, drop the **younger** track (smaller `frame_id − start_frame`). Prevents the same object living in both `tracked` and `lost`. |

`matching.py` privates: `merge_matches` (`:11`), `_indices_to_matches` (`:28`) —
combinatorial helpers, not used by the core `update` path.

---

## 4. Complete call graph

```
BYTETracker.update                                  [byte_tracker.py:159]
│
├─ joint_stracks                                    [:292]
│
├─ STrack.multi_predict                             [:32]
│     └─ KalmanFilter.multi_predict                 [kalman_filter.py:155]   ⟵ PREDICT (batch)
│
├─ matching.iou_distance                            [matching.py:73]
│     └─ matching.ious                              [:53]
│           └─ cython_bbox.bbox_overlaps  (bbox_ious)                       (external)
│
├─ matching.fuse_score                              [matching.py:173]
│
├─ matching.linear_assignment                       [matching.py:39]
│     └─ lap.lapjv                                                          (external)  ⟵ ASSIGNMENT
│
├─ STrack.update                                    [:71]
│     └─ KalmanFilter.update                        [kalman_filter.py:194]   ⟵ UPDATE
│           └─ KalmanFilter.project                 [kalman_filter.py:126]
│
├─ STrack.re_activate                               [:59]
│     ├─ KalmanFilter.update                        [kalman_filter.py:194]   ⟵ UPDATE
│     └─ BaseTrack.next_id  (only if new_id=True)   [basetrack.py:34]
│
├─ STrack.mark_lost  → BaseTrack.mark_lost          [basetrack.py:48]        ⟵ STATE→Lost
│
├─ STrack.mark_removed → BaseTrack.mark_removed     [basetrack.py:51]        ⟵ STATE→Removed
│
├─ STrack.activate                                  [:45]
│     ├─ BaseTrack.next_id                          [basetrack.py:34]        ⟵ ID MINTED
│     └─ KalmanFilter.initiate                      [kalman_filter.py:55]    ⟵ STATE INIT
│
├─ sub_stracks                                      [:306]
└─ remove_duplicate_stracks                         [:317]
      └─ matching.iou_distance                      [matching.py:73]

# Defined but NOT reached from BYTETracker.update (API completeness / other code):
STrack.predict [:26] → KalmanFilter.predict [kalman_filter.py:88]   (single-track)
KalmanFilter.gating_distance [:228] → project   (used by matching.fuse_motion/gate_cost_matrix)
```

---

## 5. Every data structure

### 5.1 Coordinate formats (three of them — conversions matter!)

| Format | Components | Used as |
|---|---|---|
| `tlbr` | `(x1, y1, x2, y2)` | Detector output; IoU input |
| `tlwh` | `(x, y, w, h)` (top-left + size) | `STrack._tlwh`, output boxes |
| `xyah` | `(cx, cy, a, h)`, `a = w/h` | **KF measurement & first 4 state dims** |

```
tlbr ──(tlbr_to_tlwh: w=x2−x1, h=y2−y1)──► tlwh
tlwh ──(tlwh_to_xyah: cx=x+w/2, cy=y+h/2, a=w/h)──► xyah   (KF input)
mean[:4]=xyah ──(tlwh property: w=a·h, x=cx−w/2, y=cy−h/2)──► tlwh   (KF output)
```

### 5.2 Kalman state (per `STrack`)
- **`mean`** — 8-vector `[cx, cy, a, h, v_cx, v_cy, v_a, v_h]`.
  - Index **7** is `v_h` (height velocity) — zeroed for non-`Tracked` tracks before predict.
- **`covariance`** — 8×8 matrix `P`.

### 5.3 `BYTETracker` pools (lists of `STrack`)
| Pool | Holds |
|---|---|
| `tracked_stracks` | currently/recently tracked tracks (mix of confirmed + unconfirmed) |
| `lost_stracks` | tracks awaiting recovery (predicted but unmatched) |
| `removed_stracks` | terminated tracks (kept for bookkeeping) |
| `strack_pool` (local) | `tracked_stracks ∪ lost_stracks` — the candidates for stage-1 matching |

### 5.4 Matching artifacts
- **Cost matrix** — `numpy` `(n_tracks × n_dets)`, entries `1 − IoU` (optionally
  `fuse_score`-weighted). Range `[0, 1]`.
- **`linear_assignment` output:**
  - `matches` — `(k × 2)` int array, rows `[track_index, det_index]`.
  - `unmatched_a` — track indices with no assignment (`x < 0`).
  - `unmatched_b` — detection indices with no assignment (`y < 0`).
- **`chi2inv95`** — dict (df → χ² 0.95 quantile); `chi2inv95[4]=9.4877` is the
  4-DOF gating threshold.

### 5.5 Global counter
- `BaseTrack._count` — single integer; `next_id()` increments and returns it.

---

## 6. The Kalman filter, fully specified (for reimplementation)

8-D state `x = [cx, cy, a, h, v_cx, v_cy, v_a, v_h]ᵀ`. Constant `dt = 1`.
Weights: `σ_p = 1/20` (position), `σ_v = 1/160` (velocity). **All noise scales with
box height `h`** (= `mean[3]`).

**Motion matrix `F` (8×8)** — identity with `F[i, 4+i] = 1` for `i ∈ {0,1,2,3}`:
```
cx' = cx + v_cx     a'  = a + v_a       (velocities copy through unchanged)
cy' = cy + v_cy     h'  = h + v_h
```

**Observation matrix `H` (4×8)** = `[I₄ | 0₄]` — measures `(cx, cy, a, h)` directly.

**`initiate(z)`** (`z` = measured `xyah`):
- `mean = [z, 0, 0, 0, 0]` (measured box, zero velocity).
- `std = [2σ_p·h, 2σ_p·h, 1e-2, 2σ_p·h, 10σ_v·h, 10σ_v·h, 1e-5, 10σ_v·h]`,
  `covariance = diag(std²)`.

**`predict(x, P)`** (process noise `Q`):
- `std_pos = [σ_p·h, σ_p·h, 1e-2, σ_p·h]`, `std_vel = [σ_v·h, σ_v·h, 1e-5, σ_v·h]`,
  `Q = diag([std_pos, std_vel]²)`.
- `x⁻ = F x`  ;  `P⁻ = F P Fᵀ + Q`.

**`project(x, P)`** (measurement noise `R`):
- `std = [σ_p·h, σ_p·h, 1e-1, σ_p·h]`, `R = diag(std²)`.
- returns `(H x, H P Hᵀ + R)`.

**`update(x, P, z)`** (measurement correction, via Cholesky):
- `(μ_p, S) = project(x, P)`  where `S` = innovation covariance.
- Kalman gain `K = P Hᵀ S⁻¹`, solved with `scipy.linalg.cho_factor` / `cho_solve`
  (numerically stable; no explicit inverse).
- innovation `y = z − μ_p`.
- `x⁺ = x + K y`  ;  `P⁺ = P − K S Kᵀ`.

**`multi_predict(X, P)`** — exactly `predict` but vectorized over N tracks
(`X` is N×8, `P` is N×8×8); builds per-track `Q` and applies `F` with batched
matmuls.

**`gating_distance(...)`** — squared Mahalanobis distance between projected state
and measurements; compared to `chi2inv95`. *Provided but the core `BYTETracker`
path doesn't call it (it uses `fuse_score` instead of motion gating).*

> **This is a *linear* KF.** Both `f` (motion) and `h` (observation) are matrices.
> An **EKF** replaces them with nonlinear `f(x)`/`h(x)` and uses their Jacobians
> `F = ∂f/∂x`, `H = ∂h/∂x` in the `predict`/`project`/`update` equations above.
> Everything in §2.4 (`BYTETracker.update`) and `matching.py` stays the same as long
> as the `initiate / predict / multi_predict / update / project` interface is preserved.

---

## 7. Object lifecycle — step by step

```
            (a detection box arrives in BYTETracker.update)
                              │
            ┌─────────────────▼────────────────────┐
   STEP 1   │ STrack(tlwh, score) constructed       │  state=New, is_activated=False,
            │ mean/covariance = None                │  no track_id yet
            └─────────────────┬────────────────────┘
                              │  (only if it stays unmatched AND score ≥ det_thresh)
            ┌─────────────────▼────────────────────┐
   STEP 2   │ activate(kf, frame_id)                │  next_id()→track_id,
            │   KF.initiate(box) → mean,cov         │  state=Tracked, tracklet_len=0,
            │   is_activated = (frame_id==1)        │  start_frame set
            └─────────────────┬────────────────────┘
                              │
        ┌─────────────────────┼───────────────────────────────┐
        │ frame_id==1 → confirmed immediately                  │
        │ frame_id>1  → "unconfirmed": is_activated stays False │
        └─────────────────────┬───────────────────────────────┘
                              │  next frame
            ┌─────────────────▼────────────────────┐
   STEP 3   │ predicted (multi_predict): mean,cov   │  state still Tracked/Lost
            │ advanced by KF                        │
            └─────────────────┬────────────────────┘
              matched?         │
        ┌────────YES───────────┴───────────NO───────────┐
        ▼                                                ▼
  update(det)  → KF.update                      mark_lost() → state=Lost
  state=Tracked, is_activated=True,             (track keeps being predicted;
  tracklet_len += 1                              eligible for re_activate)
        │                                                │
        │ (a Lost track later matched)                   │ unmatched for
        ▼                                                ▼ > max_time_lost frames
  re_activate(det) → KF.update                   mark_removed() → state=Removed  (dead)
  state=Tracked, is_activated=True
```

Unconfirmed terminal case: a track activated on `frame_id>1` that is **not** matched
on the very next frame is `mark_removed()` immediately (`byte_tracker.py:260`) —
this is the one-frame false-positive filter.

---

## 8. Every place the KalmanFilter is called

| # | Call site | KF method | Purpose |
|---|---|---|---|
| 1 | `STrack.shared_kalman = KalmanFilter()` `:14` | (construct) | Shared instance for batch predict |
| 2 | `BYTETracker.__init__` `:157` | (construct) | Per-tracker instance passed to `activate` |
| 3 | `STrack.predict` `:30` | `predict` | Single-track time update *(not used by `update`; API/baselines)* |
| 4 | `STrack.multi_predict` `:40` | `multi_predict` | **Batch predict of all pooled tracks each frame** |
| 5 | `STrack.activate` `:49` | `initiate` | Initialize state from the first detection |
| 6 | `STrack.re_activate` `:60` | `update` | Correct state when a **Lost** track is re-found |
| 7 | `STrack.update` `:83` | `update` | Correct state when a **Tracked** track is matched |
| (internal) | `KalmanFilter.update` `:214` | `project` | Innovation covariance inside every update |

So in one `BYTETracker.update` frame: **one batch predict** (#4) followed by **N
corrections** (#6/#7, one per matched track) and **M initiations** (#5, one per
new track).

---

## 9. Every place the track state changes

| Transition | Trigger | Code |
|---|---|---|
| → `New` | `STrack.__init__` (inherited default) | `basetrack.py:17` |
| → `Tracked` | `STrack.activate` (birth) | `byte_tracker.py:52` |
| → `Tracked` | `STrack.re_activate` (recovery) | `byte_tracker.py:64` |
| → `Tracked` | `STrack.update` (routine match) | `byte_tracker.py:85` |
| → `Lost` | `mark_lost()` — unmatched after stage 2 | call `byte_tracker.py:246`, def `basetrack.py:49` |
| → `Removed` | `mark_removed()` — unconfirmed unmatched | call `byte_tracker.py:260`, def `basetrack.py:52` |
| → `Removed` | `mark_removed()` — lost track expired | call `byte_tracker.py:273`, def `basetrack.py:52` |

Parallel **`is_activated`** transitions (confirmation, distinct from `state`):
`False` at `__init__` (`:21`) → `True` only at `activate` **iff** `frame_id==1`
(`:53–54`), else stays `False` until `update`/`re_activate` set it `True`
(`:86`, `:65`).

---

## 10. How the five pieces interact

```
        ┌───────────────────────────────────────────────────────────────┐
        │                        BYTETracker                             │
        │  owns: tracked_stracks, lost_stracks, removed_stracks,         │
        │        kalman_filter, frame_id, thresholds                     │
        │                                                                │
        │  per frame, update():                                          │
        │   ─ asks matching.py for cost matrices & assignments           │
        │   ─ tells each STrack to predict / update / activate / mark_*  │
        └───────┬───────────────────────────────┬───────────────────────┘
                │ creates / commands              │ asks for costs+matches
                ▼                                 ▼
        ┌───────────────┐                 ┌───────────────────────────┐
        │     STrack     │                 │        matching.py         │
        │ (extends       │                 │  iou_distance ─► cython_bbox│
        │  BaseTrack)    │                 │  fuse_score                 │
        │  holds mean,   │                 │  linear_assignment ─► lap   │
        │  cov, id, state│                 └───────────────────────────┘
        └──────┬─────────┘
               │ delegates ALL state-estimation to
               ▼
        ┌───────────────────────────┐
        │       KalmanFilter         │
        │  initiate/predict/update/  │
        │  multi_predict/project     │
        └───────────────────────────┘
               ▲
               │ provides chi2inv95 (gating constants) to
        ┌───────────────┐
        │   matching.py  │  (gate_cost_matrix/fuse_motion — optional path)
        └───────────────┘

   BaseTrack: supplies TrackState constants, the global id counter (next_id),
              and mark_lost/mark_removed to STrack (inheritance).
```

**Responsibility split (the mental model to reimplement against):**
- **`BaseTrack`** = identity + lifecycle vocabulary (IDs, states, mark_*).
- **`STrack`** = one object's *representation*: it owns a KF state and knows how to
  convert boxes ↔ KF measurements, but it **delegates all math to `KalmanFilter`**.
- **`KalmanFilter`** = pure state estimation; knows nothing about tracks, IDs, or
  matching.
- **`matching.py`** = pure functions: boxes/features → cost matrix → assignment;
  knows nothing about track lifecycle.
- **`BYTETracker`** = the conductor: holds the pools, runs the two-stage BYTE logic,
  and is the *only* component that mutates lifecycle (calls `activate`/`update`/
  `re_activate`/`mark_lost`/`mark_removed`) and orchestrates predict→match→update.

---

## 11. Reimplementation checklist (minimal viable BYTETracker)

1. `TrackState{New,Tracked,Lost,Removed}` + a global monotonic id counter.
2. A linear KF (§6): `initiate / predict / multi_predict / update / project`.
3. `STrack` with `mean/cov`, the three coordinate conversions (§5.1), and
   `activate / update / re_activate / predict(multi)`.
4. `iou_distance` (1 − IoU via any IoU routine) + `fuse_score` + a LAP/Hungarian
   `linear_assignment` returning matches + unmatched sets.
5. `BYTETracker.update` orchestration: score-split → multi_predict → stage-1
   (high, fuse_score, `match_thresh`) → stage-2 (low, `0.5`) → mark_lost →
   unconfirmed (`0.7`) → birth (`det_thresh`) → death (`max_time_lost`) → pool
   maintenance (`joint`/`sub`/`remove_duplicate`) → return confirmed tracks.

Tunables that define behavior: `track_thresh` (high/low split), `match_thresh`
(stage-1 gate), fixed `0.5`/`0.7` (stage-2/unconfirmed gates), `det_thresh =
track_thresh + 0.1` (birth), `track_buffer`/`max_time_lost` (death), `0.15`
(duplicate IoU), `0.1` (low-score floor).

---

*Cross-references:* high-level flow → `Architecture.md`; directory map →
`Repository_Structure.md`; packages → `Dependency_Report.md`.
