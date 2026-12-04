"""F005: leave-one-feature-out per phenomenon.

For each mode, the reference set is base18 + that mode's hypothesised
feature groups (the base+phenom condition of F002, size 20). Each new
feature in the set is removed one at a time and all 6 horizons are
refit; the drop in test AUPRC (mean over horizons, and per horizon)
identifies which single quantities carry the effect.

Checkpointed: results are written after every feature, and completed
(mode, feature) pairs are skipped on restart.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F
import run_eval as R

BASE_DIR = R.BASE_DIR
OUT = Path(__file__).resolve().parent / "results_f005.json"


def fit_mode(data_mode, train_prots, val, test, cols):
    Xtr, Ytr = R.stack(data_mode, train_prots, cols)
    Xte, Yte = R.stack(data_mode, test, cols)
    per_h = {}
    for hi, hns in enumerate(R.HORIZONS_NS):
        from sklearn.ensemble import HistGradientBoostingClassifier
        ytr = Ytr[:, hi]
        clf = HistGradientBoostingClassifier(**R.MODEL_PARAMS)
        if len(ytr) == 0 or ytr.min() == ytr.max():
            pred = np.full(len(Xte), float(ytr.mean()) if len(ytr) else 0.0)
        else:
            clf.fit(Xtr, ytr)
            pred = clf.predict_proba(Xte)[:, 1] if len(Xte) else np.zeros(0)
        per_h[str(hns)] = R.cell_metrics(Yte[:, hi], pred)["auprc"]
    vals = [v for v in per_h.values() if v is not None]
    return {"mean_auprc": float(np.mean(vals)) if vals else None,
            "per_horizon": per_h}


def main():
    split = json.loads((BASE_DIR / "split.json").read_text())
    order = split["train"][:]
    random.Random(12345).shuffle(order)
    train_prots = sorted(order[:20])
    data = R.load_all(str(BASE_DIR / "data" / "labels"),
                      str(Path(__file__).resolve().parent / "data" / "feat59"),
                      split["train"] + split["val"] + split["test"])
    results = {"experiment": "F005_leave_one_feature_out",
               "size": 20, "modes": {}}
    if OUT.exists():
        results = json.loads(OUT.read_text())
    for mode in R.MODES:
        cols = R.phenom_cols(mode)
        entry = results["modes"].setdefault(
            mode, {"features": [F.FEATURE_NAMES[i] for i in cols],
                   "reference": None, "drop_one": {}})
        if entry["reference"] is None:
            t0 = time.time()
            entry["reference"] = fit_mode(data[mode], train_prots,
                                          split["val"], split["test"], cols)
            print(f"{mode} reference {entry['reference']['mean_auprc']:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        for i in cols:
            name = F.FEATURE_NAMES[i]
            if name in entry["drop_one"]:
                continue
            t0 = time.time()
            sub = [c for c in cols if c != i]
            r = fit_mode(data[mode], train_prots, split["val"],
                         split["test"], sub)
            r["delta_vs_reference"] = (
                r["mean_auprc"] - entry["reference"]["mean_auprc"]
                if r["mean_auprc"] is not None else None)
            entry["drop_one"][name] = r
            print(f"{mode} -{name}: {r['mean_auprc']:.4f} "
                  f"(delta {r['delta_vs_reference']:+.4f}, "
                  f"{time.time()-t0:.0f}s)", flush=True)
            OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
