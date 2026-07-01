"""
KITTI 2D-box tracking evaluation via TrackEval (official HOTA/CLEAR/Identity).

Provides:
  - setup_gt(seqs): build the TrackEval GT folder (labels + seqmap) once.
  - evaluate(tracker_name, results_by_seq, seqs): write tracker files in KITTI
    format, run TrackEval on the 'car' class, and return a metrics dict with
    HOTA, MOTA, IDF1, IDSW, FP, FN (+ per-seq breakdown).

TrackEval predates numpy 2.0 and uses the removed aliases np.float/np.int/np.bool.
We restore them as a thin compatibility shim BEFORE importing trackeval — no edits
to the TrackEval source, and no change to any metric math.
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np

# ── numpy 2.x compatibility shim (TrackEval was written for numpy 1.x) ───────────────
# Unconditional assignment (avoids the FutureWarning that a hasattr/getattr probe raises).
np.float = float
np.int = int
np.bool = bool
np.object = object

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "TrackEval"))
import trackeval  # noqa: E402

DATASET_LABELS = PROJ / "datasets" / "KITTI" / "data_tracking_label_2" / "training" / "label_02"
EVAL_ROOT = PROJ / "output" / "trackeval"
GT_FOL = EVAL_ROOT / "gt" / "kitti" / "kitti_2d_box_train"
TRK_FOL = EVAL_ROOT / "trackers" / "kitti" / "kitti_2d_box_train"

FRAME_COUNTS = {"0000": 154, "0001": 447, "0002": 233, "0003": 144, "0004": 314}


def setup_gt(seqs):
    """Create the TrackEval KITTI GT layout (idempotent)."""
    label_dst = GT_FOL / "label_02"
    label_dst.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        shutil.copyfile(DATASET_LABELS / f"{seq}.txt", label_dst / f"{seq}.txt")
    # seqmap: "<seq> empty 000000 <n_frames>"  (row[3] = frame count = num_timesteps)
    lines = []
    for seq in seqs:
        n = FRAME_COUNTS[seq]
        lines.append(f"{seq} empty {0:06d} {n:06d}")
    (GT_FOL / "evaluate_tracking.seqmap.training").write_text("\n".join(lines) + "\n")


def _write_kitti(records, path):
    """records: list of (frame_1based, id, x, y, w, h, score) -> KITTI tracker lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for (f, tid, x, y, w, h, s) in records:
        lines.append(f"{f-1} {tid} Car -1 -1 -10 {x:.2f} {y:.2f} {x+w:.2f} {y+h:.2f} "
                     f"-1 -1 -1 -1000 -1000 -1000 -10 {s:.4f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def _mk_configs(tracker_name, seqs):
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(dict(
        USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False,
        TIME_PROGRESS=False, DISPLAY_LESS_PROGRESS=True,
        OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
        BREAK_ON_ERROR=True,
    ))
    ds_config = trackeval.datasets.Kitti2DBox.get_default_dataset_config()
    ds_config.update(dict(
        GT_FOLDER=str(GT_FOL), TRACKERS_FOLDER=str(TRK_FOL),
        TRACKERS_TO_EVAL=[tracker_name], CLASSES_TO_EVAL=["car"],
        SPLIT_TO_EVAL="training", PRINT_CONFIG=False,
    ))
    return eval_config, ds_config


def evaluate(tracker_name, results_by_seq, seqs):
    """Write tracker files, run TrackEval, return metrics dict (car class)."""
    for seq in seqs:
        _write_kitti(results_by_seq[seq], TRK_FOL / tracker_name / "data" / f"{seq}.txt")

    eval_config, ds_config = _mk_configs(tracker_name, seqs)
    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [trackeval.datasets.Kitti2DBox(ds_config)]
    metrics_list = [trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
                    trackeval.metrics.CLEAR({"PRINT_CONFIG": False, "THRESHOLD": 0.5}),
                    trackeval.metrics.Identity({"PRINT_CONFIG": False, "THRESHOLD": 0.5})]
    # silence TrackEval's own prints
    _stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, "w")
        output_res, _ = evaluator.evaluate(dataset_list, metrics_list)
    finally:
        sys.stdout.close()
        sys.stdout = _stdout

    res = output_res["Kitti2DBox"][tracker_name]

    def pack(node):
        h, c, i = node["HOTA"], node["CLEAR"], node["Identity"]
        return dict(
            HOTA=float(np.mean(h["HOTA"])) * 100.0,
            DetA=float(np.mean(h["DetA"])) * 100.0,
            AssA=float(np.mean(h["AssA"])) * 100.0,
            MOTA=float(c["MOTA"]) * 100.0,
            MOTP=float(c["MOTP"]) * 100.0,
            IDF1=float(i["IDF1"]) * 100.0,
            IDSW=int(c["IDSW"]),
            FP=int(c["CLR_FP"]),
            FN=int(c["CLR_FN"]),
            Frag=int(c["Frag"]),
            MT=int(c["MT"]),
            ML=int(c["ML"]),
        )

    out = {"COMBINED": pack(res["COMBINED_SEQ"]["car"]), "per_seq": {}}
    for seq in seqs:
        out["per_seq"][seq] = pack(res[seq]["car"])
    return out


if __name__ == "__main__":
    # quick self-test: evaluate the KF baseline + CTRV default on 0000-0004
    sys.path.insert(0, str(PROJ / "tuning"))
    from run_tracker import run_tracker
    seqs = ["0000", "0001", "0002", "0003", "0004"]
    setup_gt(seqs)
    for name, ftype in (("kf_baseline", "kf"), ("ctrv_default", "ctrv")):
        rbs = {s: run_tracker(s, ftype)[0] for s in seqs}
        m = evaluate(name, rbs, seqs)["COMBINED"]
        print(f"{name:14s}  HOTA={m['HOTA']:5.2f}  MOTA={m['MOTA']:6.2f}  "
              f"IDF1={m['IDF1']:5.2f}  IDSW={m['IDSW']:3d}  FP={m['FP']:5d}  FN={m['FN']:5d}")
