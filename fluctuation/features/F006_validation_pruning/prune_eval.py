"""F006: validation-guided pruning of the per-phenomenon feature sets.

F005 showed that for sasa_expose, sasa_bury and pocket_open, removing
single features never hurt the test score and often helped - the sets
carry noise. Selecting features by the test score would be improper,
so here the decision uses only the validation proteins:

1. Leave-one-out on validation AUPRC (same fits as F005, plus the
   validation evaluation).
2. Prune every feature whose removal improves the validation mean
   AUPRC by more than 0.002 (one pass, no iteration).
3. Evaluate the pruned set on the test proteins once.

Checkpointed like F005.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F
import run_eval as R

BASE_DIR = R.BASE_DIR
OUT = Path(__file__).resolve().parent / "results_f006.json"
PRUNE_MARGIN = 0.002


def fit_mode_both(data_mode, train_prots, val, test, cols):
    Xtr, Ytr = R.stack(data_mode, train_prots, cols)
    Xva, Yva = R.stack(data_mode, val, cols)
    Xte, Yte = R.stack(data_mode, test, cols)
    out = {"val": {}, "test": {}}
    for hi, hns in enumerate(R.HORIZONS_NS):
        ytr = Ytr[:, hi]
        clf = HistGradientBoostingClassifier(**R.MODEL_PARAMS)
        if len(ytr) == 0 or ytr.min() == ytr.max():
            pva = np.full(len(Xva), float(ytr.mean()) if len(ytr) else 0.0)
            pte = np.full(len(Xte), float(ytr.mean()) if len(ytr) else 0.0)
        else:
            clf.fit(Xtr, ytr)
            pva = clf.predict_proba(Xva)[:, 1] if len(Xva) else np.zeros(0)
            pte = clf.predict_proba(Xte)[:, 1] if len(Xte) else np.zeros(0)
        out["val"][str(hns)] = R.cell_metrics(Yva[:, hi], pva)["auprc"]
        out["test"][str(hns)] = R.cell_metrics(Yte[:, hi], pte)["auprc"]
    for k in ("val", "test"):
        vals = [v for v in out[k].values() if v is not None]
        out[k + "_mean"] = float(np.mean(vals)) if vals else None
    return out


def main():
    split = json.loads((BASE_DIR / "split.json").read_text())
    order = split["train"][:]
    random.Random(12345).shuffle(order)
    train_prots = sorted(order[:20])
    data = R.load_all(str(BASE_DIR / "data" / "labels"),
                      str(Path(__file__).resolve().parent / "data" / "feat59"),
                      split["train"] + split["val"] + split["test"])
    results = {"experiment": "F006_validation_guided_pruning",
               "size": 20, "prune_margin": PRUNE_MARGIN, "modes": {}}
    if OUT.exists():
        results = json.loads(OUT.read_text())
    for mode in R.MODES:
        cols = R.phenom_cols(mode)
        entry = results["modes"].setdefault(
            mode, {"reference": None, "drop_one": {}, "pruned": None})
        if entry["reference"] is None:
            entry["reference"] = fit_mode_both(
                data[mode], train_prots, split["val"], split["test"], cols)
            print(f"{mode} ref val {entry['reference']['val_mean']:.4f} "
                  f"test {entry['reference']['test_mean']:.4f}", flush=True)
            OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        for i in cols:
            name = F.FEATURE_NAMES[i]
            if name in entry["drop_one"]:
                continue
            sub = [c for c in cols if c != i]
            r = fit_mode_both(data[mode], train_prots, split["val"],
                              split["test"], sub)
            r["val_delta"] = r["val_mean"] - entry["reference"]["val_mean"]
            entry["drop_one"][name] = r
            print(f"{mode} -{name}: val delta {r['val_delta']:+.4f}",
                  flush=True)
            OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        if entry["pruned"] is None:
            drop = [F.FEATURE_NAMES[i] for i in cols
                    if entry["drop_one"][F.FEATURE_NAMES[i]]["val_delta"]
                    > PRUNE_MARGIN]
            keep = [i for i in cols if F.FEATURE_NAMES[i] not in drop]
            r = fit_mode_both(data[mode], train_prots, split["val"],
                              split["test"], keep)
            entry["pruned"] = {"dropped": drop, "n_kept": len(keep),
                               "val_mean": r["val_mean"],
                               "test_mean": r["test_mean"],
                               "val": r["val"], "test": r["test"]}
            print(f"{mode} pruned {len(drop)} -> test "
                  f"{r['test_mean']:.4f} (ref "
                  f"{entry['reference']['test_mean']:.4f})", flush=True)
            OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
