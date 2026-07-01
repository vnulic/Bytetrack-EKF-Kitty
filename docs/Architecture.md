# ByteTrack — Architecture & Data Flow

> Read-only analysis. Every code location below was independently read and then
> adversarially verified. Line numbers refer to the cloned `ByteTrack/` tree.
> No files were modified.

---

## 1. End-to-end pipeline

```
                 ┌─────────────────────────────────────────────────────────┐
                 │                  tools/demo_track.py                      │
                 │                 (or tools/track.py)                       │
                 └─────────────────────────────────────────────────────────┘
                                          │
        ┌───────────────┐                 ▼
        │  Image / frame │   cv2.imread / cap.read()
        └───────┬───────┘
                │
                ▼
        ┌───────────────────────────┐
        │  DETECTOR  (YOLOX)         │   Predictor.inference:
        │  preproc → model → NMS     │   yolox/models + yolox/utils/boxes (postprocess)
        └───────┬───────────────────┘
                │   detections = [x1,y1,x2,y2, score]   (tlbr + score)
                ▼
        ┌───────────────────────────────────────────────────────────────┐
        │  BYTETracker.update(output_results, img_info, img_size)         │  ← tracking entry
        │  yolox/tracker/byte_tracker.py:159                              │
        │                                                                 │
        │   (a) scale boxes; split by score:                              │
        │        high = score > track_thresh      (remain_inds)           │
        │        low  = 0.1 < score < track_thresh (inds_second)          │
        │                                                                 │
        │   (b) PREDICT all existing tracks (Kalman):                     │
        │        STrack.multi_predict(strack_pool)                        │
        │                                                                 │
        │   (c) FIRST association  (high-score dets):                     │
        │        cost = iou_distance  [+ fuse_score unless mot20]         │
        │        matches = linear_assignment(thresh=match_thresh)         │
        │        matched → STrack.update (Kalman update) / re_activate    │
        │                                                                 │
        │   (d) SECOND association (low-score dets):                      │
        │        cost = iou_distance                                      │
        │        matches = linear_assignment(thresh=0.5)                  │
        │        still-unmatched Tracked tracks → mark_lost               │
        │                                                                 │
        │   (e) UNCONFIRMED tracks (1-frame-old):                         │
        │        linear_assignment(thresh=0.7);                           │
        │        unmatched → mark_removed                                 │
        │                                                                 │
        │   (f) BIRTH: leftover high-score dets (score ≥ det_thresh)      │
        │        → STrack.activate (new id + Kalman initiate)             │
        │                                                                 │
        │   (g) DEATH: lost tracks older than max_time_lost → mark_removed │
        │                                                                 │
        │   (h) merge/dedup pools; return activated tracks                │
        └───────┬─────────────────────────────────────────────────────────┘
                │   output_stracks  (tlwh, track_id, score)
                ▼
        ┌───────────────────────────┐
        │  OUTPUT                    │   plot_tracking (demo) / write MOT txt (eval)
        └───────────────────────────┘
```

---

## 2. Verified code-location map (Phase-2 Step 5)

| Question | Symbol | File:line | Notes |
|---|---|---|---|
| Where tracking is **instantiated** | `BYTETracker(args, frame_rate=...)` | `tools/demo_track.py:184` | also `imageflow_demo` ~`:252` |
| Where tracking **starts each frame** | `BYTETracker.update` | `byte_tracker.py:159` | per-frame entry; `frame_id += 1` |
| Where the **KalmanFilter is created** | `STrack.shared_kalman = KalmanFilter()` | `byte_tracker.py:14` | shared class instance (for batch predict) |
| | `self.kalman_filter = KalmanFilter()` | `byte_tracker.py:157` | per-tracker instance, passed to `activate` |
| Where **prediction** happens (single) | `STrack.predict` (def `:26`, call `:30`) | `byte_tracker.py:30` | `self.kalman_filter.predict(...)` |
| Where **prediction** happens (batch) | `STrack.multi_predict` (def `:33`, call `:40`) | `byte_tracker.py:40` | `shared_kalman.multi_predict(...)` — used by `update` |
| Where **update/correction** happens | `STrack.update` (def `:71`, call `:83`) | `byte_tracker.py:83` | `self.kalman_filter.update(...)` |
| | `STrack.re_activate` | `byte_tracker.py:60` | KF update when a Lost track is re-found |
| | `STrack.activate` → `initiate` | `byte_tracker.py:49` | KF state initialized from first detection |
| Where **linear/Hungarian assignment** runs | `linear_assignment` (def `:39`, solver `:43`) | `matching.py:43` | `lap.lapjv(...)` (Jonker–Volgenant) |
| Where **IoU matching** runs | `iou_distance` (def `:73`) → `ious` → `bbox_ious` | `matching.py:73` / `:65` | `cython_bbox.bbox_overlaps` |
| Where **track IDs are created** | `STrack.activate` → `self.next_id()` | `byte_tracker.py:48` | `next_id` increments `BaseTrack._count` (`basetrack.py:35`) |
| Where tracks become **Lost** | `track.mark_lost()` | `byte_tracker.py:246` | sets `TrackState.Lost` (`basetrack.py:49`) |
| Where tracks become **Removed** | `track.mark_removed()` | `byte_tracker.py:260` & `:273` | `:260` unmatched unconfirmed; `:273` lost-expired (`basetrack.py:52`) |
| **TrackState** definition | `TrackState` (New/Tracked/Lost/Removed) | `basetrack.py:5–9` | |

> The "def line vs. call line" distinction in the verification pass is purely
> cosmetic — both are listed above so the reader can see the method *and* the exact
> statement that does the work.

---

## 3. The two-stage association ("BYTE")

ByteTrack's signature idea: **don't throw away low-confidence detections.**

```
detections ──► split by score
                │
   high (>track_thresh)        low (0.1 .. track_thresh)
        │                            │
        ▼                            │
  STAGE 1: match high dets to        │
  ALL tracks (tracked + lost)        │
  cost = (1-IoU) fused w/ score      │
        │                            │
   unmatched tracks ────────────────►│
                                     ▼
                            STAGE 2: match the still-Tracked
                            unmatched tracks to LOW dets
                            cost = (1-IoU)
                                     │
                            still unmatched ──► mark_lost
```

- **Stage 1** uses `iou_distance` + `fuse_score` (the IoU cost is multiplied by
  detection confidence; skipped when `--mot20`). Threshold `match_thresh`.
- **Stage 2** recovers tracks using low-score boxes (occlusion/blur) with a fixed
  threshold `0.5`. This is what makes ByteTrack robust without a ReID network.
- **Unconfirmed** (brand-new, single-frame) tracks are matched separately
  (threshold `0.7`) and removed immediately if unmatched.

---

## 4. Track lifecycle (state machine)

```
                       ┌─────────┐
   detection ─────────►│   New   │ (BaseTrack default; is_activated=False)
                       └────┬────┘
                  activate()│  (assign id, KF.initiate)
                            ▼
                       ┌─────────┐  update()/re_activate()  ┌─────────┐
                       │ Tracked │◄──────────────────────────│  Lost   │
                       └────┬────┘   (matched again)          └────┬────┘
            no match in     │                                      │ frame gap >
            stage 1 & 2     │ mark_lost()                          │ max_time_lost
                            ▼                                      ▼
                       ┌─────────┐                            ┌─────────┐
                       │  Lost   │── unmatched & expired ─────►│ Removed │
                       └─────────┘                            └─────────┘

   Unconfirmed (activated on frame>1, not yet re-matched):
       matched   → Tracked (is_activated=True)
       unmatched → Removed   (mark_removed, byte_tracker.py:260)
```

**Confirmation rule (important):** a track activated on a frame *after* the first
keeps `is_activated = False` until it is matched again; only confirmed
(`is_activated = True`) tracks appear in the output. This suppresses one-frame
false positives. (On frame 1, tracks are activated as confirmed immediately —
`byte_tracker.py:53–54`.)

---

## 5. The Kalman filter today (and the EKF hook)

`yolox/tracker/kalman_filter.py` implements a **linear, constant-velocity** filter:

- **State (8-D):** `x, y, a, h, vx, vy, va, vh` — bbox center, aspect ratio,
  height, and their velocities.
- **Motion model:** linear `_motion_mat` (8×8, `dt = 1`) → constant velocity.
- **Observation model:** linear `_update_mat` (4×8) — the box `(x, y, a, h)` is a
  direct linear observation of the state.
- **Update:** standard Kalman correction via `scipy.linalg.cho_factor/cho_solve`.
- **Gating:** Mahalanobis distance vs. `chi2inv95` (available, but the core
  `BYTETracker.update` path uses `fuse_score`, not motion gating).

> **EKF extension point.** Because the model is fully linear, the "Extended" KF
> generalization means replacing the constant matrices with nonlinear functions
> `f(x)` (motion) and/or `h(x)` (observation) **plus their Jacobians**
> `F = ∂f/∂x`, `H = ∂h/∂x`, evaluated each step. The natural insertion is inside
> `kalman_filter.py` (`predict` / `project` / `update`), since `STrack` only ever
> *delegates* to that object — the association code in `matching.py` and the
> lifecycle logic in `byte_tracker.py` need not change. See `Tracker_DeepDive.md`
> for the exact call sites.

---

## 6. Tracker-internal data flow (one frame)

```
strack_pool = tracked_stracks ∪ lost_stracks
      │
      ├─ STrack.multi_predict ──► every track's (mean, covariance) advanced
      │
      ├─ iou_distance(strack_pool, high_dets) ─► cost matrix ─► fuse_score
      │        └─ linear_assignment ─► (matches, u_track, u_detection)
      │              matches: STrack.update | STrack.re_activate
      │
      ├─ iou_distance(remaining Tracked, low_dets)
      │        └─ linear_assignment(0.5) ─► matches → update/re_activate
      │              leftover Tracked → mark_lost
      │
      ├─ iou_distance(unconfirmed, u_detection) + fuse_score
      │        └─ linear_assignment(0.7) → matched update; unmatched mark_removed
      │
      ├─ for new high-score u_detection with score ≥ det_thresh: STrack.activate
      ├─ for lost track with (frame_id - end_frame) > max_time_lost: mark_removed
      │
      └─ tracked/lost/removed pools rebuilt (joint_stracks / sub_stracks /
         remove_duplicate_stracks) → return [t for t in tracked if t.is_activated]
```

---

## 7. Cross-references

- Module-level reverse engineering of `yolox/tracker/`: **`Tracker_DeepDive.md`**
- Directory map: **`Repository_Structure.md`**
- Packages & install plan: **`Dependency_Report.md`**
