"""Feature evaluation for the fluctuation family, on the fixed base.

Uses the base split, labels, model and metrics exactly as
work/base/evaluate.py (HistGradientBoosting, same params, one model per
mode x horizon, AUPRC primary). Feature conditions:

  base18        : base res_X 18 columns only (reproduction check)
  base+all59    : base 18 + all 59 new features
  base+phenom   : base 18 + the hypothesised groups for each phenomenon
  base+<group>  : base 18 + one group (common/sasa/rotamer/identity/ss/pocket)
  phenom-<group>: (ablation) base+phenom with one of its groups removed,
                  evaluated per mode

Output JSON mirrors the base results structure per condition.
"""
import argparse
import io
import json
import pickle
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F

BASE_DIR = Path("/home/hatch/workspace/fluctuation-research/work/base")
sys.path.insert(0, str(BASE_DIR))
from evaluate import (HORIZONS_NS, MODEL_PARAMS, MODES, cell_metrics)  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

GROUP_IDX = {g: [F.FEATURE_NAMES.index(n) for n in cols]
             for g, cols in F.GROUP_FEATURES.items()}


def phenom_cols(mode):
    cols = []
    for g in F.PHENOMENON_GROUPS[mode]:
        for i in GROUP_IDX[g]:
            if i not in cols:
                cols.append(i)
    return cols


def condition_cols(name, mode):
    """feat59 column indices for a condition (base18 -> [])."""
    if name == "base18":
        return []
    if name == "base+all59":
        return list(range(len(F.FEATURE_NAMES)))
    if name == "base+phenom":
        return phenom_cols(mode)
    if name == "final":
        # recommended set: phenom groups + GNM + void (F017)
        cols = phenom_cols(mode)
        for g in ("gnm", "void"):
            cols += [i for i in GROUP_IDX[g] if i not in cols]
        return cols
    if name == "phenom+void":
        cols = phenom_cols(mode)
        cols += [i for i in GROUP_IDX["void"] if i not in cols]
        return cols
    if name == "phenom+gnm+void":
        cols = phenom_cols(mode)
        for g in ("gnm", "void"):
            cols += [i for i in GROUP_IDX[g] if i not in cols]
        return cols
    if name == "phenom+anm":
        cols = phenom_cols(mode)
        cols += [i for i in GROUP_IDX["anm"] if i not in cols]
        return cols
    if name == "phenom+gnm+anm":
        cols = phenom_cols(mode)
        for g in ("gnm", "anm"):
            cols += [i for i in GROUP_IDX[g] if i not in cols]
        return cols
    if name == "phenom+gnm2":
        cols = phenom_cols(mode)
        for g in ("gnm", "gnm2"):
            cols += [i for i in GROUP_IDX[g] if i not in cols]
        return cols
    if name == "phenom+gnm+context":
        cols = phenom_cols(mode)
        for g in ("gnm", "context"):
            cols += [i for i in GROUP_IDX[g] if i not in cols]
        return cols
    if name == "phenom+gnm":
        cols = phenom_cols(mode)
        cols += [i for i in GROUP_IDX["gnm"] if i not in cols]
        return cols
    if name == "phenom+rotcf":
        cols = phenom_cols(mode)
        cols += [i for i in GROUP_IDX["rotcf"] if i not in cols]
        return cols
    if name == "phenom+elec":
        cols = phenom_cols(mode)
        cols += [i for i in GROUP_IDX["elec"] if i not in cols]
        return cols
    if name == "all+context":
        return list(range(59)) + list(GROUP_IDX["context"])
    if name == "phenom+context":
        cols = phenom_cols(mode)
        cols += [i for i in GROUP_IDX["context"] if i not in cols]
        return cols
    if name == "phenom+pocket2":
        cols = phenom_cols(mode)
        if mode in ("pocket_open", "pocket_close"):
            cols += [i for i in GROUP_IDX["pocket2"] if i not in cols]
        return cols
    if name == "phenom+idrot":
        cols = phenom_cols(mode)
        if mode == "rot_flip":
            cols += [i for i in GROUP_IDX["identity"] if i not in cols]
        return cols
    if name.startswith("base+"):
        return list(GROUP_IDX[name[5:]])
    if name.startswith("phenom-"):
        drop = name[7:]
        return [i for i in phenom_cols(mode) if i not in GROUP_IDX[drop]]
    raise ValueError(name)


def load_all(labels_dir, feat_dir, proteins):
    """{mode: {protein: (X18, X59, Y)}}"""
    data = {m: {} for m in MODES}
    for prot in proteins:
        z = np.load(Path(labels_dir) / f"{prot}.npz")
        fz = np.load(Path(feat_dir) / f"{prot}.npz")
        for mode in MODES:
            Xs, Fs, Ys = [], [], []
            for r in (1, 2, 3):
                res = z[f"r{r}_{mode}_res"]
                if len(res):
                    Xs.append(z[f"r{r}_res_X"][res])
                    fkey = next((f"r{r}_feat{v}" for v in (115, 111, 107, 103, 96, 88, 77, 67, 59)
                                 if f"r{r}_feat{v}" in fz), None)
                    Fs.append(fz[fkey][res])
                    Ys.append(z[f"r{r}_{mode}_y"])
            if Xs:
                data[mode][prot] = (np.concatenate(Xs),
                                    np.concatenate(Fs),
                                    np.concatenate(Ys))
    return data


def stack(data_mode, proteins, cols):
    Xs, Ys = [], []
    for p in proteins:
        if p in data_mode:
            X18, X59, Y = data_mode[p]
            X = np.hstack([X18, X59[:, cols]]) if cols else X18
            Xs.append(X)
            Ys.append(Y)
    if not Xs:
        return np.zeros((0, 18 + len(cols)), np.float32), \
            np.zeros((0, 6), np.uint8)
    return np.concatenate(Xs), np.concatenate(Ys)


def macro(per_mode, part):
    vals = {"auprc": [], "auroc": [], "brier": [], "ece": []}
    for mode in MODES:
        for hns in HORIZONS_NS:
            c = per_mode[mode][part][str(hns)]
            for k in vals:
                if c[k] is not None:
                    vals[k].append(c[k])
    return {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}


def run_condition(name, data, split, order, sizes, modes=MODES):
    train_all, val, test = split["train"], split["val"], split["test"]
    out = {"sizes": {}}
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {}
        t0_all = time.time()
        model_bytes = 0
        infer_time = 0.0
        for mode in modes:
            cols = condition_cols(name, mode)
            Xtr, Ytr = stack(data[mode], train_prots, cols)
            Xva, Yva = stack(data[mode], val, cols)
            Xte, Yte = stack(data[mode], test, cols)
            cells = {"n_train": int(len(Xtr)), "n_features": int(18 + len(cols)),
                     "val": {}, "test": {}}
            for hi, hns in enumerate(HORIZONS_NS):
                ytr = Ytr[:, hi]
                clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
                if len(ytr) == 0 or ytr.min() == ytr.max():
                    p = float(ytr.mean()) if len(ytr) else 0.0
                    pred_va = np.full(len(Xva), p)
                    pred_te = np.full(len(Xte), p)
                else:
                    clf.fit(Xtr, ytr)
                    buf = io.BytesIO()
                    pickle.dump(clf, buf)
                    model_bytes += len(buf.getvalue())
                    t0 = time.time()
                    pred_te = clf.predict_proba(Xte)[:, 1] if len(Xte) \
                        else np.zeros(0)
                    infer_time += time.time() - t0
                    pred_va = clf.predict_proba(Xva)[:, 1] if len(Xva) \
                        else np.zeros(0)
                cells["val"][str(hns)] = cell_metrics(Yva[:, hi], pred_va)
                cells["test"][str(hns)] = cell_metrics(Yte[:, hi], pred_te)
            per_mode[mode] = cells
        elapsed = time.time() - t0_all
        out["sizes"][str(size)] = {
            "train_proteins": train_prots,
            "train_seconds": elapsed - infer_time,
            "test_infer_seconds_all_models": infer_time,
            "model_size_bytes_total": int(model_bytes),
            "peak_rss_mb": resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "macro_val": macro(per_mode, "val") if modes == MODES else None,
            "macro_test": macro(per_mode, "test") if modes == MODES else None,
            "per_mode": per_mode,
        }
        print(f"{name} size={size} macro_test="
              f"{out['sizes'][str(size)]['macro_test']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(BASE_DIR / "data" / "labels"))
    ap.add_argument("--feat", default=str(
        Path(__file__).resolve().parent / "data" / "feat59"))
    ap.add_argument("--split", default=str(BASE_DIR / "split.json"))
    ap.add_argument("--conditions", required=True,
                    help="comma list, e.g. base18,base+all59,base+phenom")
    ap.add_argument("--sizes", default="20")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    split = json.loads(Path(args.split).read_text())
    order = split["train"][:]
    random.Random(12345).shuffle(order)
    sizes = [int(s) for s in args.sizes.split(",")]
    data = load_all(args.labels, args.feat,
                    split["train"] + split["val"] + split["test"])
    results = {"experiment": "fluctuation_features_eval",
               "model_params": MODEL_PARAMS,
               "learning_curve_order": order,
               "conditions": {}}
    for name in args.conditions.split(","):
        results["conditions"][name] = run_condition(
            name, data, split, order, sizes)
        Path(args.out).write_text(json.dumps(results, indent=2,
                                             ensure_ascii=False))
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
