"""
Repeatable staged grid-search over CTRV EKF parameters (Milestone 2.3).

Detections are cached, so every configuration is a cheap deterministic tracker pass
(over the same detections) + a fast TrackEval evaluation. The search is therefore
fully reproducible: rerunning this script reproduces output/tuning/results.csv exactly.

Strategy (see docs/M2.3_Parameter_Tuning.md):
  Stage A : 2-D grid over the coupled yaw regime  std_yaw x init_std_omega  (4x4)
  Stage B : from Stage-A best, 1-D sweeps of std_acc_weight, meas_pos_weight, init_v_weight
  Stage C : confirm init_std_theta
  + the production DEFAULT config and the KF baseline as references.

Selection (experimental evidence only): maximise IDF1 (association quality — what CTRV is
meant to improve) then HOTA, subject to a MOTA no-regression guardrail vs the KF baseline,
with ID switches as the final tie-break. FPS reported to confirm real-time.

Usage:  python tuning/grid_search.py
Outputs: output/tuning/results.csv, output/tuning/best_config.json
"""
import csv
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

DEFAULTS = dict(std_yaw=0.1, init_std_omega=1.0, std_acc_weight=0.05,
                meas_pos_weight=0.05, init_v_weight=10.0, init_std_theta=math.pi)
PARAM_KEYS = list(DEFAULTS.keys())

# MOTA guardrail: a candidate may not lose more than this many MOTA points vs KF baseline.
MOTA_GUARDRAIL = 1.0


def _full(params):
    """Fill a partial param dict with defaults."""
    p = dict(DEFAULTS)
    p.update(params)
    return p


def run_config(name, filter_type, params, stage):
    """Run one config over all sequences, evaluate, return a flat result row."""
    rbs = {}
    total_frames = 0
    total_track = 0.0
    total_det = 0.0
    for s in SEQS:
        recs, info = run_tracker(s, filter_type, params if filter_type == "ctrv" else None)
        rbs[s] = recs
        total_frames += info["n_frames"]
        total_track += info["track_secs"]
        total_det += float(sum(info["det_times"]))
    m = eval_kitti.evaluate(name, rbs, SEQS)["COMBINED"]

    track_fps = total_frames / total_track if total_track > 0 else float("inf")
    e2e_fps = total_frames / (total_det + total_track) if (total_det + total_track) > 0 else 0.0

    row = dict(name=name, stage=stage, filter=filter_type)
    fp = _full(params) if filter_type == "ctrv" else {k: "" for k in PARAM_KEYS}
    for k in PARAM_KEYS:
        row[k] = fp[k]
    row.update(dict(HOTA=m["HOTA"], MOTA=m["MOTA"], IDF1=m["IDF1"], IDSW=m["IDSW"],
                    FP=m["FP"], FN=m["FN"], Frag=m["Frag"], DetA=m["DetA"], AssA=m["AssA"],
                    MT=m["MT"], ML=m["ML"],
                    track_fps=round(track_fps, 1), e2e_fps=round(e2e_fps, 1)))
    row["_metrics"] = m
    return row


def fmt_row(r):
    return (f"{r['name']:22s} HOTA={r['HOTA']:5.2f} MOTA={r['MOTA']:6.2f} "
            f"IDF1={r['IDF1']:5.2f} IDSW={r['IDSW']:3d} FP={r['FP']:5d} FN={r['FN']:5d} "
            f"AssA={r['AssA']:5.2f} trkFPS={r['track_fps']:7.1f}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_kitti.setup_gt(SEQS)
    results = []

    # ── references ───────────────────────────────────────────────────────────────────
    print("== references ==")
    kf = run_config("kf_baseline", "kf", {}, "ref")
    results.append(kf); print(fmt_row(kf))
    dfl = run_config("ctrv_default", "ctrv", {}, "ref")
    results.append(dfl); print(fmt_row(dfl))
    kf_mota = kf["MOTA"]

    # ── Stage A: coupled yaw regime ─────────────────────────────────────────────────
    print("\n== Stage A: std_yaw x init_std_omega ==")
    stageA = []
    for sy in [1e-3, 1e-2, 3e-2, 1e-1]:
        for so in [0.01, 0.05, 0.2, 1.0]:
            name = f"A_sy{sy:g}_so{so:g}"
            r = run_config(name, "ctrv", dict(std_yaw=sy, init_std_omega=so), "A")
            results.append(r); stageA.append(r); print(fmt_row(r))

    def score(r):  # higher is better; guardrail as hard filter applied by caller
        return (r["IDF1"], r["HOTA"], -r["IDSW"])

    valid = [r for r in stageA if r["MOTA"] >= kf_mota - MOTA_GUARDRAIL]
    poolA = valid if valid else stageA
    bestA = max(poolA, key=score)
    print(f"-> Stage A best: {bestA['name']} (IDF1={bestA['IDF1']:.2f}, "
          f"HOTA={bestA['HOTA']:.2f}, MOTA={bestA['MOTA']:.2f})")
    base = dict(std_yaw=bestA["std_yaw"], init_std_omega=bestA["init_std_omega"])

    # ── Stage B: 1-D sweeps around Stage-A best (skip the default point already tested) ─
    print("\n== Stage B: std_acc_weight / meas_pos_weight / init_v_weight ==")
    stageB = []
    sweeps = {
        "std_acc_weight": [0.025, 0.05, 0.1],
        "meas_pos_weight": [0.025, 0.05, 0.1],
        "init_v_weight": [5.0, 10.0, 20.0],
    }
    for key, vals in sweeps.items():
        for v in vals:
            if v == DEFAULTS[key]:
                continue  # default value already represented by bestA
            params = dict(base); params[key] = v
            name = f"B_{key}{v:g}"
            r = run_config(name, "ctrv", params, "B")
            results.append(r); stageB.append(r); print(fmt_row(r))

    poolB = [r for r in ([bestA] + stageB) if r["MOTA"] >= kf_mota - MOTA_GUARDRAIL] or \
            ([bestA] + stageB)
    bestB = max(poolB, key=score)
    base2 = {k: (bestB[k] if bestB[k] != "" else DEFAULTS[k]) for k in PARAM_KEYS}
    print(f"-> Stage B best: {bestB['name']} (IDF1={bestB['IDF1']:.2f}, "
          f"HOTA={bestB['HOTA']:.2f}, MOTA={bestB['MOTA']:.2f})")

    # ── Stage C: confirm init_std_theta ──────────────────────────────────────────────
    print("\n== Stage C: init_std_theta ==")
    stageC = []
    for v in [math.pi / 2]:
        params = dict(base2); params["init_std_theta"] = v
        r = run_config(f"C_theta{v:.3f}", "ctrv", params, "C")
        results.append(r); stageC.append(r); print(fmt_row(r))

    # ── final selection over all CTRV configs ────────────────────────────────────────
    ctrv_rows = [r for r in results if r["filter"] == "ctrv"]
    valid_all = [r for r in ctrv_rows if r["MOTA"] >= kf_mota - MOTA_GUARDRAIL]
    pool = valid_all if valid_all else ctrv_rows
    best = max(pool, key=score)

    # ── write CSV + best config ──────────────────────────────────────────────────────
    cols = (["name", "stage", "filter"] + PARAM_KEYS +
            ["HOTA", "MOTA", "IDF1", "IDSW", "FP", "FN", "Frag", "DetA", "AssA",
             "MT", "ML", "track_fps", "e2e_fps"])
    with open(OUT_DIR / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    best_params = {k: (best[k] if best[k] != "" else DEFAULTS[k]) for k in PARAM_KEYS}
    with open(OUT_DIR / "best_config.json", "w") as f:
        json.dump(dict(name=best["name"], params=best_params,
                       metrics=best["_metrics"],
                       kf_baseline=kf["_metrics"], ctrv_default=dfl["_metrics"]),
                  f, indent=2)

    print("\n== SELECTED ==")
    print(fmt_row(best))
    print("params:", json.dumps(best_params))
    print(f"\nwrote {OUT_DIR/'results.csv'} and {OUT_DIR/'best_config.json'}")


if __name__ == "__main__":
    main()
