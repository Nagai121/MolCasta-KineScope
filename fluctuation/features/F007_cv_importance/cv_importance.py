"""F007: feature importance by cross-validation inside the training
proteins, then one test evaluation of the selected set.

For each mode, the input is base18 + all 59 new features (77 columns).
The 20 training proteins are split into 5 protein-level folds. For
each fold and horizon a model is fitted on the other 16 proteins;
on the held-out fold each column is shuffled (2 repeats) and the
AUPRC drop is the importance. Features whose mean drop over folds,
horizons and repeats exceeds 0.002 form the selected set, which is
then fitted on all 20 training proteins and evaluated on the test
proteins once. The test score plays no role in the selection.

Checkpointed per mode.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F
import run_eval as R

BASE_DIR = R.BASE_DIR
OUT = Path(__file__).resolve().parent / "results_f007.json"
ALL_COLS = list(range(18 + 59))
NAMES = ["rsasa0", "loc_r0", "deg8", "deg10", "ss0", "ss_nbr_frac",
         "rel_pos", "is_hydrophobic", "is_aromatic", "is_charged",
         "is_polar", "is_pro", "is_gly", "chi1_sin", "chi1_cos",
         "has_chi1", "phi_sin", "phi_cos"] + F.FEATURE_NAMES[:59]
THRESH = 0.002
N_REP = 2


def stack_all(data_mode, proteins, cols):
    """cols index the combined 77 columns (0-17 base, 18+ new)."""
    base = [c for c in cols if c < 18]
    new = [c - 18 for c in cols if c >= 18]
    Xs, Ys = [], []
    for p in proteins:
        if p in data_mode:
            X18, X59, Y = data_mode[p]
            parts = []
            if base:
                parts.append(X18[:, base])
            if new:
                parts.append(X59[:, new])
            Xs.append(np.hstack(parts))
            Ys.append(Y)
    if not Xs:
        return np.zeros((0, len(cols)), np.float32), \
            np.zeros((0, 6), np.uint8)
    return np.concatenate(Xs), np.concatenate(Ys)


def auprc(y, p):
    if y.min() == y.max():
        return None
    return float(average_precision_score(y, p))


def main():
    split = json.loads((BASE_DIR / "split.json").read_text())
    order = split["train"][:]
    random.Random(12345).shuffle(order)
    train_prots = sorted(order[:20])
    fold_order = train_prots[:]
    random.Random(999).shuffle(fold_order)
    folds = [sorted(fold_order[i::5]) for i in range(5)]
    data = R.load_all(str(BASE_DIR / "data" / "labels"),
                      str(Path(__file__).resolve().parent / "data" / "feat59"),
                      split["train"] + split["val"] + split["test"])
    results = {"experiment": "F007_cv_importance_selection",
               "size": 20, "threshold": THRESH, "modes": {}}
    if OUT.exists():
        results = json.loads(OUT.read_text())
    for mode in R.MODES:
        if mode in results["modes"] and \
                results["modes"][mode].get("selected_test") is not None:
            continue
        t0 = time.time()
        drops = np.zeros(len(ALL_COLS))
        counts = np.zeros(len(ALL_COLS))
        for fi, fold in enumerate(folds):
            tr = [p for p in train_prots if p not in fold]
            Xtr, Ytr = stack_all(data[mode], tr, ALL_COLS)
            Xho, Yho = stack_all(data[mode], fold, ALL_COLS)
            rng = np.random.default_rng(20261204 + fi)
            for hi in range(len(R.HORIZONS_NS)):
                ytr, yho = Ytr[:, hi], Yho[:, hi]
                if len(ytr) == 0 or ytr.min() == ytr.max() or \
                        yho.min() == yho.max():
                    continue
                clf = HistGradientBoostingClassifier(**R.MODEL_PARAMS)
                clf.fit(Xtr, ytr)
                base = auprc(yho, clf.predict_proba(Xho)[:, 1])
                if base is None:
                    continue
                for j in range(len(ALL_COLS)):
                    ds = []
                    for _ in range(N_REP):
                        Xs = Xho.copy()
                        Xs[:, j] = rng.permutation(Xs[:, j])
                        ds.append(base - auprc(
                            yho, clf.predict_proba(Xs)[:, 1]))
                    drops[j] += float(np.mean(ds))
                    counts[j] += 1
        mean_drop = drops / np.maximum(counts, 1)
        ranking = sorted(
            ({"feature": NAMES[j], "mean_drop": float(mean_drop[j])}
             for j in range(len(ALL_COLS))),
            key=lambda d: -d["mean_drop"])
        selected = [j for j in range(len(ALL_COLS))
                    if mean_drop[j] > THRESH]
        if len(selected) < 10:
            top = sorted(range(len(ALL_COLS)),
                         key=lambda j: -mean_drop[j])[:10]
            selected = sorted(top)
        Xtr, Ytr = stack_all(data[mode], train_prots, selected)
        Xte, Yte = stack_all(data[mode], split["test"], selected)
        per_h = {}
        for hi, hns in enumerate(R.HORIZONS_NS):
            ytr = Ytr[:, hi]
            clf = HistGradientBoostingClassifier(**R.MODEL_PARAMS)
            if len(ytr) == 0 or ytr.min() == ytr.max():
                pred = np.full(len(Xte),
                               float(ytr.mean()) if len(ytr) else 0.0)
            else:
                clf.fit(Xtr, ytr)
                pred = clf.predict_proba(Xte)[:, 1] if len(Xte) \
                    else np.zeros(0)
            per_h[str(hns)] = R.cell_metrics(Yte[:, hi], pred)["auprc"]
        vals = [v for v in per_h.values() if v is not None]
        results["modes"][mode] = {
            "ranking": ranking,
            "selected": [NAMES[j] for j in selected],
            "selected_test": {"mean_auprc": float(np.mean(vals)),
                              "per_horizon": per_h}}
        print(f"{mode}: selected {len(selected)} -> test "
              f"{np.mean(vals):.4f} ({time.time()-t0:.0f}s)", flush=True)
        OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
