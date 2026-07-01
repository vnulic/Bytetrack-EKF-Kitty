"""
Validate the cached-detection tracker harness against the existing M2.2 outputs.

If the harness is faithful, running it over cached detections must reproduce:
  - KF baseline  ==  output/kitti_0001_kf.txt
  - CTRV default ==  output/kitti_0001_ctrv.txt
(both MOTChallenge format). We compare line-by-line with a small float tolerance.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tuning"))
from run_tracker import run_tracker, write_motchallenge  # noqa: E402

OUT = PROJ / "output"


def parse_mot(path):
    rows = {}
    for ln in Path(path).read_text().strip().splitlines():
        if not ln.strip():
            continue
        p = ln.split(",")
        f, tid = int(p[0]), int(p[1])
        box = tuple(round(float(v), 2) for v in p[2:6])
        rows[(f, tid)] = box
    return rows


def compare(name, records, ref_path, tol=0.05):
    tmp = OUT / f"_val_{name}.txt"
    write_motchallenge(records, tmp)
    got = parse_mot(tmp)
    ref = parse_mot(ref_path)
    keys = set(got) | set(ref)
    only_got = [k for k in got if k not in ref]
    only_ref = [k for k in ref if k not in got]
    nmism = 0
    max_d = 0.0
    for k in set(got) & set(ref):
        for a, b in zip(got[k], ref[k]):
            d = abs(a - b)
            max_d = max(max_d, d)
            if d > tol:
                nmism += 1
                break
    print(f"\n=== {name} vs {Path(ref_path).name} ===")
    print(f"  rows: harness={len(got)}  ref={len(ref)}  common={len(set(got)&set(ref))}")
    print(f"  only-in-harness={len(only_got)}  only-in-ref={len(only_ref)}")
    print(f"  box mismatches (> {tol}px) among common keys: {nmism}")
    print(f"  max per-coord diff among common keys: {max_d:.3f} px")
    ok = (len(only_got) == 0 and len(only_ref) == 0 and nmism == 0)
    print(f"  RESULT: {'EXACT MATCH' if ok else 'DIFFERENCES (see above)'}")
    return ok


def main():
    rec_kf, info_kf = run_tracker("0001", "kf")
    compare("kf", rec_kf, OUT / "kitti_0001_kf.txt")
    print(f"  [kf] track {info_kf['track_ms_per_update_frame']:.2f} ms/upd-frame")

    rec_ctrv, info_ctrv = run_tracker("0001", "ctrv", params={})  # defaults == M2.2
    compare("ctrv-default", rec_ctrv, OUT / "kitti_0001_ctrv.txt")
    print(f"  [ctrv] track {info_ctrv['track_ms_per_update_frame']:.2f} ms/upd-frame")


if __name__ == "__main__":
    main()
