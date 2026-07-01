"""
Phase 3 — final benchmark: ByteTrack + original KF  vs  ByteTrack + tuned CTRV EKF.

Reports (car class, KITTI TrackEval), combined and per-sequence over 0000-0004:
    MOTA, IDF1, HOTA, FP, FN, ID switches, and FPS (tracker-only + end-to-end).
Also computes per-sequence GT "turn content" (share of moving frame-steps with
|yaw rate| > 5 deg/s, from 3D rotation_y) to characterise each scene for the
qualitative analysis.

Outputs: output/tuning/benchmark.json
Usage:   python tuning/phase3_benchmark.py
"""
import json
import math
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tuning"))
from run_tracker import run_tracker            # noqa: E402
import eval_kitti                              # noqa: E402

SEQS = ["0000", "0001", "0002", "0003", "0004"]
OUT_DIR = PROJ / "output" / "tuning"
LABELS = PROJ / "datasets" / "KITTI" / "data_tracking_label_2" / "training" / "label_02"
VEHICLE = {"Car", "Van", "Truck"}


def load_best():
    with open(OUT_DIR / "best_config.json") as f:
        return json.load(f)


def timed_run(seq, ftype, params, repeats=5):
    """Return (records, det_secs, best_track_secs) with tracker timed over `repeats`."""
    recs, info = run_tracker(seq, ftype, params)
    det_secs = float(sum(info["det_times"]))
    best_track = info["track_secs"]
    for _ in range(repeats - 1):
        _, info2 = run_tracker(seq, ftype, params)
        best_track = min(best_track, info2["track_secs"])
    return recs, det_secs, best_track, info["n_frames"]


def gt_turn_content(seq):
    """Share of moving GT vehicle frame-steps with |yaw rate| > 5 deg/s (10 Hz)."""
    tracks = {}
    for ln in (LABELS / f"{seq}.txt").read_text().strip().splitlines():
        p = ln.split()
        frame, tid, typ = int(p[0]), int(p[1]), p[2]
        if typ not in VEHICLE or tid < 0:
            continue
        loc_x, loc_z, ry = float(p[13]), float(p[15]), float(p[14])
        tracks.setdefault(tid, []).append((frame, loc_x, loc_z, ry))
    n_moving = n_turning = 0
    for tid, rows in tracks.items():
        rows.sort()
        for (f0, x0, z0, r0), (f1, x1, z1, r1) in zip(rows, rows[1:]):
            if f1 - f0 != 1:
                continue
            speed = math.hypot(x1 - x0, z1 - z0) / 0.1        # m/s
            if speed < 0.5:
                continue
            n_moving += 1
            dyaw = abs(math.atan2(math.sin(r1 - r0), math.cos(r1 - r0))) / 0.1  # rad/s
            if math.degrees(dyaw) > 5.0:
                n_turning += 1
    return dict(moving_steps=n_moving,
                turn_share=(100.0 * n_turning / n_moving) if n_moving else 0.0)


def main():
    eval_kitti.setup_gt(SEQS)
    best = load_best()
    configs = [("kf", "kf", None), ("ctrv_tuned", "ctrv", best["params"])]

    bench = {"configs": {}, "per_seq_turn": {s: gt_turn_content(s) for s in SEQS},
             "best_params": best["params"]}

    for name, ftype, params in configs:
        rbs = {}
        det_total = track_total = frames_total = 0.0
        per_seq_time = {}
        for s in SEQS:
            recs, det_s, trk_s, nf = timed_run(s, ftype, params)
            rbs[s] = recs
            det_total += det_s
            track_total += trk_s
            frames_total += nf
            per_seq_time[s] = dict(det_s=det_s, track_s=trk_s, frames=nf)
        ev = eval_kitti.evaluate(name, rbs, SEQS)
        track_fps = frames_total / track_total
        e2e_fps = frames_total / (det_total + track_total)
        det_fps = frames_total / det_total
        bench["configs"][name] = dict(
            filter=ftype,
            combined=ev["COMBINED"], per_seq=ev["per_seq"],
            track_fps=round(track_fps, 1), e2e_fps=round(e2e_fps, 2),
            det_fps=round(det_fps, 2),
            track_ms_per_frame=round(1e3 * track_total / frames_total, 3),
        )

    (OUT_DIR / "benchmark.json").write_text(json.dumps(bench, indent=2))

    # ── print tables ─────────────────────────────────────────────────────────────────
    kf, ct = bench["configs"]["kf"], bench["configs"]["ctrv_tuned"]
    print("\n=== COMBINED (0000-0004, car) ===")
    hdr = f"{'metric':10s} {'KF':>10s} {'CTRV-tuned':>12s} {'delta':>8s}"
    print(hdr); print("-" * len(hdr))
    for k in ["HOTA", "MOTA", "IDF1", "AssA", "DetA", "IDSW", "FP", "FN", "Frag"]:
        a, b = kf["combined"][k], ct["combined"][k]
        d = b - a
        print(f"{k:10s} {a:10.2f} {b:12.2f} {d:+8.2f}")
    print(f"{'trk_fps':10s} {kf['track_fps']:10.1f} {ct['track_fps']:12.1f}")
    print(f"{'e2e_fps':10s} {kf['e2e_fps']:10.2f} {ct['e2e_fps']:12.2f}  "
          f"(det-only {kf['det_fps']:.1f} fps)")

    print("\n=== per-sequence IDF1 / MOTA / IDSW  (KF -> CTRV) + GT turn share ===")
    print(f"{'seq':5s} {'turn%':>6s} {'IDF1_kf':>8s} {'IDF1_ct':>8s} {'MOTA_kf':>8s} "
          f"{'MOTA_ct':>8s} {'IDSW_kf':>8s} {'IDSW_ct':>8s}")
    for s in SEQS:
        t = bench["per_seq_turn"][s]["turn_share"]
        a, b = kf["per_seq"][s], ct["per_seq"][s]
        print(f"{s:5s} {t:6.1f} {a['IDF1']:8.2f} {b['IDF1']:8.2f} {a['MOTA']:8.2f} "
              f"{b['MOTA']:8.2f} {a['IDSW']:8d} {b['IDSW']:8d}")
    print(f"\nwrote {OUT_DIR/'benchmark.json'}")


if __name__ == "__main__":
    main()
