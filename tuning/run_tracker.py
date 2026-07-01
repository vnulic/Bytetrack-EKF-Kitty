"""
Tracker harness over cached detections — KF baseline and tunable CTRV EKF.

Runs the UNMODIFIED BYTETracker on cached YOLOX detections. The CTRV EKF is wired
in by the exact runtime injection validated in M2.2 (no edit to byte_tracker.py /
matching.py / basetrack.py):

  1. rebind byte_tracker.KalmanFilter      -> CTRV factory  (BYTETracker.__init__)
  2. set STrack.shared_kalman               -> CTRV instance (multi_predict)
  3. monkey-patch STrack.predict / .multi_predict to zero the size-rate at index 8
     (vh in the 9-D layout) instead of 7, for non-Tracked tracks.

Parameter tuning is done through `TunableCTRVEKF`, a thin subclass of the production
`CTRVExtendedKalmanFilter` that exposes the five tuning constants. Its DEFAULTS equal
the production values, so `--filter ctrv` with no overrides reproduces M2.2 exactly.
The production ekf.py is left untouched.

The detection -> tracker loop replicates run_kitti.py precisely (tracker.update is
called only on frames with >=1 vehicle detection; 1-based frame ids).
"""
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJ = Path(__file__).resolve().parent.parent
REPO = PROJ / "ByteTrack"
sys.path.insert(0, str(REPO))

import yolox.tracker.byte_tracker as bt
from yolox.tracker.byte_tracker import BYTETracker, STrack
from yolox.tracker.basetrack import BaseTrack, TrackState
from yolox.tracker.ekf import CTRVExtendedKalmanFilter

CACHE_DIR = PROJ / "output" / "det_cache"

# Tracker args — identical to run_kitti.py.
TRACK_THRESH = 0.5
TRACK_BUFFER = 30
MATCH_THRESH = 0.8
FRAME_RATE = 30


class _Args:
    track_thresh = TRACK_THRESH
    track_buffer = TRACK_BUFFER
    match_thresh = MATCH_THRESH
    mot20 = False


# ── tunable CTRV: production class + the 5 tuning constants (defaults == production) ──
class TunableCTRVEKF(CTRVExtendedKalmanFilter):
    """CTRVExtendedKalmanFilter with the six tuning constants exposed.

    Process-noise constants (std_acc_weight, std_yaw) are already ctor args of the
    base class; the initial-covariance constants and the measurement-noise scale are
    exposed here. Defaults are the **M2.2 baseline** values (pre-tuning), so the default
    config reproduces the M2.2 CTRV run used as the sweep reference (verified exact on
    seq 0001). The M2.3-recommended value (init_std_omega=0.01) has been applied to the
    production filter in ekf.py; it is left at 1.0 here so the historical baseline stays
    reproducible. Parameter tuning only — no CTRV equation is modified.
    """
    def __init__(self, std_acc_weight=1. / 20, std_yaw=1e-1,
                 init_v_weight=10.0, init_std_theta=math.pi, init_std_omega=1.0,
                 meas_pos_weight=1. / 20, dt=1.0, eps_omega=1e-4):
        super().__init__(dt=dt, eps_omega=eps_omega,
                         std_acc_weight=std_acc_weight, std_yaw=std_yaw)
        self._init_v_weight = float(init_v_weight)
        self._init_std_theta = float(init_std_theta)
        self._init_std_omega = float(init_std_omega)
        self._meas_pos_weight = float(meas_pos_weight)   # box measurement-noise scale (R)

    def _measurement_noise(self, mean):
        """Measurement noise R (box cx,cy,h scaled by meas_pos_weight; a fixed).

        Identical form to the base filter; only the position weight is exposed for
        tuning. Default meas_pos_weight == base _std_weight_position (1/20).
        """
        h = float(mean[3])
        sp = self._meas_pos_weight
        std = [sp * h, sp * h, 1e-1, sp * h]
        return np.diag(np.square(std))

    def initiate(self, measurement):
        cx, cy, a, h = (float(x) for x in measurement)
        mean = np.array([cx, cy, a, h, 0., 0., 0., 0., 0.], dtype=float)
        sp, sv = self._std_weight_position, self._std_weight_velocity
        std = [
            2 * sp * h,                      # cx
            2 * sp * h,                      # cy
            1e-2,                            # a
            2 * sp * h,                      # h
            self._init_v_weight * sv * h,    # v
            self._init_std_theta,            # theta
            self._init_std_omega,            # omega
            1e-5,                            # va
            10 * sv * h,                     # vh
        ]
        return mean, np.diag(np.square(std))


# ── monkey-patched STrack methods: size-freeze at index 8 (vh in 9-D layout) ─────────
def _ctrv_predict(self):
    mean_state = self.mean.copy()
    if self.state != TrackState.Tracked:
        mean_state[8] = 0
    self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)


def _ctrv_multi_predict(stracks):
    if len(stracks) > 0:
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][8] = 0
        multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(
            multi_mean, multi_covariance)
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov


# originals (to restore when running the KF baseline)
_ORIG_PREDICT = STrack.predict
_ORIG_MULTI = STrack.__dict__["multi_predict"]
_ORIG_BT_KF = bt.KalmanFilter
_ORIG_SHARED = STrack.shared_kalman


def _inject_ctrv(params):
    factory = lambda: TunableCTRVEKF(**params)
    bt.KalmanFilter = factory
    STrack.shared_kalman = TunableCTRVEKF(**params)
    STrack.predict = _ctrv_predict
    STrack.multi_predict = staticmethod(_ctrv_multi_predict)


def _restore_kf():
    bt.KalmanFilter = _ORIG_BT_KF
    STrack.shared_kalman = _ORIG_SHARED
    STrack.predict = _ORIG_PREDICT
    STrack.multi_predict = staticmethod(_ORIG_MULTI)


def load_cache(seq):
    with open(CACHE_DIR / f"{seq}.pkl", "rb") as f:
        return pickle.load(f)


def run_tracker(seq, filter_type="kf", params=None):
    """Run BYTETracker over cached detections.

    Returns (records, info) where records is a list of
    (frame_id_1based, track_id, x, y, w, h, score) and info has timing/det stats.
    """
    params = params or {}
    cache = load_cache(seq)
    dets = cache["dets"]
    h, w = cache["img_hw"]
    test_size = cache["test_size"]
    n_frames = cache["n_frames"]

    # reset global track-id counter so ids start at 1 for each run
    BaseTrack._count = 0
    if filter_type == "ctrv":
        _inject_ctrv(params)
    else:
        _restore_kf()

    tracker = BYTETracker(_Args(), frame_rate=FRAME_RATE)

    records = []
    track_secs = 0.0
    n_update_frames = 0
    try:
        for frame_id in range(1, n_frames + 1):
            det = dets.get(frame_id, np.zeros((0, 7), dtype=np.float32))
            if len(det) == 0:
                continue
            det_t = torch.from_numpy(np.ascontiguousarray(det))
            t0 = time.perf_counter()
            online = tracker.update(det_t, [h, w], test_size)
            track_secs += time.perf_counter() - t0
            n_update_frames += 1
            for t in online:
                tlwh = t.tlwh
                if tlwh[2] * tlwh[3] > 0:
                    records.append((frame_id, t.track_id,
                                    float(tlwh[0]), float(tlwh[1]),
                                    float(tlwh[2]), float(tlwh[3]), float(t.score)))
    finally:
        if filter_type == "ctrv":
            _restore_kf()

    info = {
        "seq": seq,
        "n_frames": n_frames,
        "n_update_frames": n_update_frames,
        "track_secs": track_secs,
        "track_ms_per_update_frame": 1e3 * track_secs / max(n_update_frames, 1),
        "det_times": cache.get("det_times", []),
    }
    return records, info


# ── result writers ──────────────────────────────────────────────────────────────────
def write_motchallenge(records, path):
    """MOTChallenge format (matches run_kitti.py output for validation)."""
    lines = [f"{f},{tid},{x:.2f},{y:.2f},{ww:.2f},{hh:.2f},{s:.3f},-1,-1,-1"
             for (f, tid, x, y, ww, hh, s) in records]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def write_kitti(records, path):
    """KITTI tracking format (0-based frame, type Car, score last) for TrackEval."""
    lines = []
    for (f, tid, x, y, ww, hh, s) in records:
        x1, y1, x2, y2 = x, y, x + ww, y + hh
        lines.append(
            f"{f-1} {tid} Car -1 -1 -10 "
            f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"-1 -1 -1 -1000 -1000 -1000 -10 {s:.4f}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
