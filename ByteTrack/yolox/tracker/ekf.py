# vim: expandtab:ts=4:sw=4
"""
Extended Kalman Filter for ByteTrack — Milestone 1 (interface-compatible).

This module adds a NEW class `ExtendedKalmanFilter` with EXACTLY the same public
API as `yolox.tracker.kalman_filter.KalmanFilter`:

    initiate, predict, multi_predict, project, update, gating_distance

It is a structural EKF: the predict/update steps are written in terms of a
(possibly nonlinear) state-transition f(x) and observation h(x) together with
their Jacobians F = df/dx and H = dh/dx. For THIS milestone f and h are the
original *linear* constant-velocity / direct-box model, so the Jacobians are the
constant matrices F = _motion_mat, H = _update_mat and the filter is numerically
identical to the original KalmanFilter — ByteTrack therefore runs unchanged.

Milestone 2 will subclass / override only {_f, _jacobian_f, _process_noise,
initiate, multi_predict} to obtain the CTRV state model; the predict/update/
project/gating_distance machinery below stays the same.

Nothing in BYTETracker, matching.py, BaseTrack, or the track management is
modified by this file.
"""
import math

import numpy as np
import scipy.linalg


# 0.95 quantile of the chi-square distribution, N=1..9 (Mahalanobis gating).
chi2inv95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919}


class ExtendedKalmanFilter(object):
    """
    EKF for tracking 8-D bounding-box state (x, y, a, h, vx, vy, va, vh).

    Milestone-1 model (linear):
        f(x) = F x       (constant velocity)        => F_jacobian = _motion_mat
        h(x) = H x       (direct box observation)   => H_jacobian = _update_mat

    Because the model is linear, this EKF equals the original linear KalmanFilter.
    """

    def __init__(self):
        ndim, dt = 4, 1.

        # State-transition matrix F (also the Jacobian for the linear model).
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        # Observation matrix H (also the Jacobian for the linear model).
        self._update_mat = np.eye(ndim, 2 * ndim)

        # Uncertainty weights (relative to box height) — identical to KalmanFilter.
        self._std_weight_position = 1. / 20
        self._std_weight_velocity = 1. / 160

    # ── model hooks (overridden by the CTRV variant in Milestone 2) ──────────────
    def _f(self, mean):
        """Nonlinear state transition f(x). Linear here: F x."""
        return np.dot(mean, self._motion_mat.T)

    def _jacobian_f(self, mean):
        """Jacobian dF/dx at `mean`. Constant for the linear model."""
        return self._motion_mat

    def _h(self, mean):
        """Observation function h(x). Linear here: H x."""
        return np.dot(self._update_mat, mean)

    def _jacobian_h(self, mean):
        """Jacobian dH/dx at `mean`. Constant for the linear model."""
        return self._update_mat

    def _process_noise(self, mean):
        """Process-noise covariance Q (height-scaled diagonal)."""
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3]]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3]]
        return np.diag(np.square(np.r_[std_pos, std_vel]))

    def _measurement_noise(self, mean):
        """Measurement-noise covariance R (height-scaled diagonal)."""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3]]
        return np.diag(np.square(std))

    # ── public API (identical signatures to KalmanFilter) ────────────────────────
    def initiate(self, measurement):
        """Create track from an unassociated measurement (x, y, a, h)."""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3]]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        """EKF time update:  x = f(x);  P = F P F^T + Q  (F evaluated at prior)."""
        motion_cov = self._process_noise(mean)
        F = self._jacobian_f(mean)
        mean = self._f(mean)
        covariance = np.linalg.multi_dot((F, covariance, F.T)) + motion_cov
        return mean, covariance

    def project(self, mean, covariance):
        """Project state to measurement space:  (h(x),  H P H^T + R)."""
        innovation_cov = self._measurement_noise(mean)
        H = self._jacobian_h(mean)
        proj_mean = self._h(mean)
        proj_cov = np.linalg.multi_dot((H, covariance, H.T))
        return proj_mean, proj_cov + innovation_cov

    def multi_predict(self, mean, covariance):
        """Vectorized predict over N tracks (linear model — matches KalmanFilter)."""
        std_pos = [
            self._std_weight_position * mean[:, 3],
            self._std_weight_position * mean[:, 3],
            1e-2 * np.ones_like(mean[:, 3]),
            self._std_weight_position * mean[:, 3]]
        std_vel = [
            self._std_weight_velocity * mean[:, 3],
            self._std_weight_velocity * mean[:, 3],
            1e-5 * np.ones_like(mean[:, 3]),
            self._std_weight_velocity * mean[:, 3]]
        sqr = np.square(np.r_[std_pos, std_vel]).T

        motion_cov = []
        for i in range(len(mean)):
            motion_cov.append(np.diag(sqr[i]))
        motion_cov = np.asarray(motion_cov)

        mean = np.dot(mean, self._motion_mat.T)
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        covariance = np.dot(left, self._motion_mat.T) + motion_cov
        return mean, covariance

    def update(self, mean, covariance, measurement):
        """EKF measurement update (Cholesky-solved gain; H evaluated at prior)."""
        projected_mean, projected_cov = self.project(mean, covariance)
        H = self._jacobian_h(mean)

        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower), np.dot(covariance, H.T).T,
            check_finite=False).T
        innovation = measurement - projected_mean

        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((
            kalman_gain, projected_cov, kalman_gain.T))
        return new_mean, new_covariance

    def gating_distance(self, mean, covariance, measurements,
                        only_position=False, metric='maha'):
        """Squared Mahalanobis distance between state and measurements."""
        mean, covariance = self.project(mean, covariance)
        if only_position:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]

        d = measurements - mean
        if metric == 'gaussian':
            return np.sum(d * d, axis=1)
        elif metric == 'maha':
            cholesky_factor = np.linalg.cholesky(covariance)
            z = scipy.linalg.solve_triangular(
                cholesky_factor, d.T, lower=True, check_finite=False,
                overwrite_b=True)
            squared_maha = np.sum(z * z, axis=0)
            return squared_maha
        else:
            raise ValueError('invalid distance metric')


class CTRVExtendedKalmanFilter(ExtendedKalmanFilter):
    """
    Milestone 2 — CTRV (Constant Turn-Rate and Velocity) motion model.

    State layout B (9-D), box kept in the first four slots so ByteTrack's
    `mean[:4] == [cx, cy, a, h]` invariant holds unchanged:

        x = [cx, cy, a, h, v, theta, omega, va, vh]
              0   1  2  3  4    5      6    7   8

      cx, cy : box centre (px)              v     : centre speed (px / frame)
      a      : aspect ratio w/h             theta : heading (rad)
      h      : box height (px)              omega : yaw rate (rad / frame)
      va, vh : aspect- and height-rate (constant-velocity scale sub-model)

    Only the *motion* model is nonlinear; the measurement model stays linear,
        z = H x = [cx, cy, a, h],   H = [I4 | 0]  (4x9),
    so `project`, `update`, `gating_distance`, `_h`, `_jacobian_h` and
    `_measurement_noise` are INHERITED UNCHANGED from ExtendedKalmanFilter
    (Milestone 1). `predict` is also inherited — it already calls the model
    hooks `_f`, `_jacobian_f`, `_process_noise` that we override below.

    dt = 1 frame (consistent with the original KalmanFilter); v and omega are
    therefore per-frame quantities.
    """

    def __init__(self, dt=1.0, eps_omega=1e-4,
                 std_acc_weight=1. / 20, std_yaw=1e-1):
        # Observation matrix H = [I4 | 0] (4x9): selects [cx, cy, a, h] = mean[:4].
        self._update_mat = np.eye(4, 9)
        # Scale-block weights — identical to the original KalmanFilter.
        self._std_weight_position = 1. / 20
        self._std_weight_velocity = 1. / 160
        self._dt = float(dt)
        self._eps_omega = float(eps_omega)
        self._std_acc_weight = float(std_acc_weight)   # long. accel std (x height)
        self._std_yaw = float(std_yaw)                 # yaw-accel std (rad/frame^2)

    # ── nonlinear CTRV state transition f(x) ─────────────────────────────────────
    def _f(self, mean):
        cx, cy, a, h, v, th, w, va, vh = (float(x) for x in mean)
        T = self._dt
        c, s = math.cos(th), math.sin(th)
        if abs(w) < self._eps_omega:
            # First-order small-omega expansion (keeps omega's effect on position
            # so f and its Jacobian stay mutually consistent; reduces to straight
            # motion at omega = 0). Avoids the 1/omega singularity.
            dcx = v * T * c - 0.5 * v * T * T * w * s
            dcy = v * T * s + 0.5 * v * T * T * w * c
        else:
            thp = th + w * T
            sp, cp = math.sin(thp), math.cos(thp)
            dcx = (v / w) * (sp - s)
            dcy = (v / w) * (c - cp)
        return np.array([cx + dcx, cy + dcy, a + va * T, h + vh * T,
                         v, th + w * T, w, va, vh], dtype=float)

    # ── analytic Jacobian F = df/dx (9x9) ────────────────────────────────────────
    def _jacobian_f(self, mean):
        cx, cy, a, h, v, th, w, va, vh = (float(x) for x in mean)
        T = self._dt
        c, s = math.cos(th), math.sin(th)
        F = np.eye(9)
        F[2, 7] = T          # a'     = a + va*T
        F[3, 8] = T          # h'     = h + vh*T
        F[5, 6] = T          # theta' = theta + omega*T
        if abs(w) < self._eps_omega:
            F[0, 4] = T * c - 0.5 * T * T * w * s              # d cx'/d v
            F[0, 5] = -v * T * s - 0.5 * v * T * T * w * c     # d cx'/d theta
            F[0, 6] = -0.5 * v * T * T * s                     # d cx'/d omega
            F[1, 4] = T * s + 0.5 * T * T * w * c              # d cy'/d v
            F[1, 5] = v * T * c - 0.5 * v * T * T * w * s      # d cy'/d theta
            F[1, 6] = 0.5 * v * T * T * c                      # d cy'/d omega
        else:
            thp = th + w * T
            sp, cp = math.sin(thp), math.cos(thp)
            F[0, 4] = (sp - s) / w
            F[0, 5] = (v / w) * (cp - c)
            F[0, 6] = (v * T / w) * cp - (v / (w * w)) * (sp - s)
            F[1, 4] = (c - cp) / w
            F[1, 5] = (v / w) * (sp - s)
            F[1, 6] = (v * T / w) * sp - (v / (w * w)) * (c - cp)
        return F

    # ── process noise Q (9x9) ────────────────────────────────────────────────────
    def _process_noise(self, mean):
        h = float(mean[3])
        th = float(mean[5])
        T = self._dt
        sp, sv = self._std_weight_position, self._std_weight_velocity
        sa = self._std_acc_weight * h     # longitudinal accel std (height-scaled)
        sw = self._std_yaw                # yaw-acceleration std
        c, s = math.cos(th), math.sin(th)
        # CTRV motion noise driven by (long. accel, yaw accel): Q_m = G diag(sa^2,sw^2) G^T
        G = np.array([
            [0.5 * T * T * c, 0.0],
            [0.5 * T * T * s, 0.0],
            [T,               0.0],
            [0.0,             0.5 * T * T],
            [0.0,             T],
        ])
        Qm = G @ np.diag([sa * sa, sw * sw]) @ G.T   # over [cx, cy, v, theta, omega]
        Q = np.zeros((9, 9))
        midx = [0, 1, 4, 5, 6]
        Q[np.ix_(midx, midx)] = Qm
        # constant-velocity scale block (mirrors the original KalmanFilter diagonal)
        Q[2, 2] = (1e-2) ** 2          # a
        Q[3, 3] = (sp * h) ** 2        # h
        Q[7, 7] = (1e-5) ** 2          # va
        Q[8, 8] = (sv * h) ** 2        # vh
        return Q

    # ── initialisation: build 9-state from a (cx, cy, a, h) measurement ──────────
    def initiate(self, measurement):
        cx, cy, a, h = (float(x) for x in measurement)
        mean = np.array([cx, cy, a, h, 0., 0., 0., 0., 0.], dtype=float)
        sp, sv = self._std_weight_position, self._std_weight_velocity
        std = [
            2 * sp * h,    # cx
            2 * sp * h,    # cy
            1e-2,          # a
            2 * sp * h,    # h
            10 * sv * h,   # v     (speed unknown -> large)
            math.pi,       # theta (heading unknown -> large)
            0.01,          # omega (M2.3-tuned cold-start yaw-rate std; was 1.0 in M2.2 —
                           #        anchoring omega near 0 at birth stops the cold-start
                           #        omega-overfit; +3.2 IDF1 / +1.75 HOTA vs KF on 0000-0004.
                           #        See docs/M2.3_Results.md. Parameter-only change.)
            1e-5,          # va
            10 * sv * h,   # vh
        ]
        return mean, np.diag(np.square(std))

    # ── batched predict (loop form — correct, not optimised; see constraints) ────
    def multi_predict(self, mean, covariance):
        mean = np.asarray(mean, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        out_mean = np.empty_like(mean)
        out_cov = np.empty_like(covariance)
        for i in range(len(mean)):
            out_mean[i], out_cov[i] = self.predict(mean[i], covariance[i])
        return out_mean, out_cov
