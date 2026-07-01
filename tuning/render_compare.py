"""
Render side-by-side KF vs tuned-CTRV tracking videos for qualitative inspection.

Left panel = ByteTrack + original KF, right = ByteTrack + tuned CTRV EKF, over the
same frames/detections. Box colour encodes track id (per method), so the eye can
follow track continuity through turns and occlusions.

Usage:  python tuning/render_compare.py --seqs 0004 0000
Output: output/compare_<seq>_kf_vs_ctrv.mp4   (git-ignored; local evidence only)
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tuning"))
sys.path.insert(0, str(PROJ / "ByteTrack"))
from run_tracker import run_tracker            # noqa: E402
from yolox.utils.visualize import plot_tracking  # noqa: E402

IMG_ROOT = PROJ / "datasets" / "KITTI" / "data_tracking_image_2" / "training" / "image_02"


def records_by_frame(records):
    d = defaultdict(lambda: ([], [], []))
    for (f, tid, x, y, w, h, s) in records:
        d[f][0].append([x, y, w, h]); d[f][1].append(tid); d[f][2].append(s)
    return d


def render(seq, best_params):
    rec_kf = records_by_frame(run_tracker(seq, "kf")[0])
    rec_ct = records_by_frame(run_tracker(seq, "ctrv", best_params)[0])
    frames = sorted((IMG_ROOT / seq).glob("*.png"))
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    out = PROJ / "output" / f"compare_{seq}_kf_vs_ctrv.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * w, h + 30))
    for fid, fp in enumerate(frames, 1):
        img = cv2.imread(str(fp))
        tl, ti, _ = rec_kf.get(fid, ([], [], []))
        left = plot_tracking(img.copy(), tl, ti, frame_id=fid)
        tl2, ti2, _ = rec_ct.get(fid, ([], [], []))
        right = plot_tracking(img.copy(), tl2, ti2, frame_id=fid)
        cv2.putText(left, "KF", (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(right, "CTRV-tuned", (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        canvas = cv2.copyMakeBorder(cv2.hconcat([left, right]), 0, 30, 0, 0,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
        vw.write(canvas)
    vw.release()
    print(f"[{seq}] wrote {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["0004", "0000"])
    args = ap.parse_args()
    best = json.load(open(PROJ / "output" / "tuning" / "best_config.json"))["params"]
    for s in args.seqs:
        render(s, best)


if __name__ == "__main__":
    main()
