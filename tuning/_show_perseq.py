import json
from pathlib import Path
PROJ = Path(__file__).resolve().parent.parent
b = json.load(open(PROJ / "output" / "tuning" / "benchmark.json"))
kf, ct = b["configs"]["kf"], b["configs"]["ctrv_tuned"]
print(f"{'seq':5s} {'move':>6s} {'turn%':>6s} | {'FP_kf':>6s} {'FP_ct':>6s} {'dFP':>5s} | "
      f"{'FN_kf':>6s} {'FN_ct':>6s} | {'HOTA_kf':>7s} {'HOTA_ct':>7s} | {'AssA_kf':>7s} {'AssA_ct':>7s}")
for s in ["0000", "0001", "0002", "0003", "0004"]:
    t = b["per_seq_turn"][s]; a = kf["per_seq"][s]; c = ct["per_seq"][s]
    print(f"{s:5s} {t['moving_steps']:6d} {t['turn_share']:6.1f} | "
          f"{a['FP']:6d} {c['FP']:6d} {c['FP']-a['FP']:+5d} | {a['FN']:6d} {c['FN']:6d} | "
          f"{a['HOTA']:7.2f} {c['HOTA']:7.2f} | {a['AssA']:7.2f} {c['AssA']:7.2f}")
