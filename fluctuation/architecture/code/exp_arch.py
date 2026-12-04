"""Architecture experiments for the fluctuation family (7 phenomena).

Runs on the fixed base provided by the base team:
- labels: one .npz per protein, 3 replicas, candidate residue indices and
  binary labels (n, 6 horizons) per mode, plus the full per-residue static
  feature matrix res_X (18 columns, t=0 structure only) for every residue.
- split: fixed protein-level split (train 20 / val 5 / test 5).
- metrics: AUPRC (main), AUROC, Brier, ECE (15 equal bins) - same formulas
  as the base evaluate.py, copied verbatim below.

Feature sets (all derived from the t=0 structure only; no probe MD):
- base : the 18 static features of the candidate residue itself.
- thr  : base + explicit definition features: distance of the t=0 value
         to the phenomenon threshold, neighbourhood mean distance to the
         pocket thresholds, and products of those distances with local
         packing / structured-neighbour fraction. The thresholds are taken
         verbatim from phenomena.md section 2.
- seq  : base + sequence-neighbourhood distribution features. For windows
         of +-2, +-4, +-8 residues along the chain, the mean / std / max /
         min of neighbours' rSASA, neighbourhood rSASA, degree and
         structured flag, plus centre-minus-window-mean differences, plus
         the structured flag and rSASA of the i-4 and i+4 partners.
- spat : base + spatial-neighbourhood distribution features, built from
         the base's neighbours data (t=0 C-alpha coordinates and the
         8.0 / 12.0 angstrom neighbour lists, CSR form, self excluded).
         For each radius: mean / std / max / min of neighbours' rSASA,
         structured flag and degree, fraction exposed, fraction near the
         0.25 threshold, distance-weighted mean rSASA, and centre-minus-
         neighbourhood-mean differences. The pocket neighbourhood in the
         label definition includes the centre residue itself, so the
         neighbour count from the lists plus 1 matches the label count.
- seqspatthr: seq + spat + thr.

Training organisations:
- sep        : one HistGradientBoosting model per mode x horizon (base way)
- pool_mode  : one model per horizon, all 7 modes pooled, mode one-hot added
- pool_horizon: one model per mode, all 6 horizons pooled, horizon added
- pool_both  : one single model for everything

The script prints one line  CONFIG_RESULT {json}  per (size, config) as soon
as it finishes, so a dropped Colab session still leaves usable results.
"""
from __future__ import annotations

import io
import json
import pickle
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

MODES = ("rot_flip", "sasa_expose", "sasa_bury", "ss_form", "ss_diss",
         "pocket_open", "pocket_close")
HORIZONS_NS = (1, 5, 10, 30, 50, 90)
MODEL_PARAMS = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                    min_samples_leaf=20, early_stopping=False,
                    random_state=20261204)

# res_X column indices (gen_labels.py order)
C_RSASA, C_LOC_R, C_DEG8, C_DEG10, C_SS, C_SSFRAC = 0, 1, 2, 3, 4, 5


def ece15(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 14)
    total = 0.0
    for b in range(15):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def cell_metrics(y, p):
    y = np.asarray(y)
    out = {"n": int(len(y)), "base_rate": float(y.mean()) if len(y) else None}
    if len(y) == 0 or y.min() == y.max():
        out.update({"auprc": None, "auroc": None, "brier": None, "ece": None})
        return out
    out["auprc"] = float(average_precision_score(y, p))
    out["auroc"] = float(roc_auc_score(y, p))
    out["brier"] = float(brier_score_loss(y, p))
    out["ece"] = ece15(y, p)
    return out


def thr_features(X, mode, nbr_cnt):
    """Explicit definition (threshold) features from phenomena.md sec. 2."""
    rsasa, loc = X[:, C_RSASA], X[:, C_LOC_R]
    deg, ss, ssfrac = X[:, C_DEG8], X[:, C_SS], X[:, C_SSFRAC]
    feats = [
        rsasa - 0.25, np.abs(rsasa - 0.25),          # sasa threshold distance
        loc - 0.35, loc - 0.15, np.abs(loc - 0.25),   # pocket thresholds
        (0.25 - rsasa) * deg, (rsasa - 0.25) * deg,   # distance x packing
        (0.25 - rsasa) * ssfrac, ss * 1.0,
        nbr_cnt.astype(np.float32), np.log1p(nbr_cnt),
        (loc - rsasa),                                # centre vs neighbourhood
    ]
    return np.column_stack(feats).astype(np.float32)


def seq_features(Xfull, res_idx):
    """Sequence-neighbourhood distribution features around each candidate."""
    n = len(Xfull)
    cols = [C_RSASA, C_LOC_R, C_DEG8, C_SS]
    out = []
    for w in (2, 4, 8):
        stats = []
        for r in res_idx:
            lo, hi = max(0, r - w), min(n, r + w + 1)
            idx = [i for i in range(lo, hi) if i != r]
            nb = Xfull[idx][:, cols] if idx else np.zeros((1, len(cols)), np.float32)
            stats.append(np.concatenate([
                nb.mean(axis=0), nb.std(axis=0), nb.max(axis=0), nb.min(axis=0),
                Xfull[r, cols] - nb.mean(axis=0),
            ]))
        out.append(np.asarray(stats, dtype=np.float32))
    # i-4 / i+4 partners (helix geometry), 0-filled with a validity flag
    partner = []
    for r in res_idx:
        row = []
        for d in (-4, 4):
            j = r + d
            if 0 <= j < n:
                row += [1.0, Xfull[j, C_SS], Xfull[j, C_RSASA], Xfull[j, C_LOC_R]]
            else:
                row += [0.0, 0.0, 0.0, 0.0]
        partner.append(row)
    out.append(np.asarray(partner, dtype=np.float32))
    return np.concatenate(out, axis=1)


NEIGHBORS_DIR = None  # set from main() when a spatial feature set is used


def spat_features(Xfull, res_idx, nbr):
    """Spatial-neighbourhood distribution features from the CSR lists."""
    cols = [C_RSASA, C_SS, C_DEG8]
    out = []
    for key in ("nbr8", "nbr12"):
        ptr, idx, dist = nbr[f"{key}_ptr"], nbr[f"{key}_idx"], nbr[f"{key}_dist"]
        rows = []
        for r in res_idx:
            j = idx[ptr[r]:ptr[r + 1]]
            d = dist[ptr[r]:ptr[r + 1]]
            if len(j):
                nb = Xfull[j][:, cols]
                w = 1.0 / (d + 1.0)
                rows.append(np.concatenate([
                    nb.mean(axis=0), nb.std(axis=0), nb.max(axis=0), nb.min(axis=0),
                    [np.mean(Xfull[j, C_RSASA] >= 0.25),
                     np.mean(np.abs(Xfull[j, C_RSASA] - 0.25) < 0.05),
                     np.mean(Xfull[j, C_SS]),
                     (w * Xfull[j, C_RSASA]).sum() / w.sum(),
                     Xfull[r, C_RSASA] - nb[:, 0].mean(),
                     Xfull[r, C_SS] - nb[:, 1].mean()],
                ]))
            else:
                rows.append(np.zeros(18, dtype=np.float32))
        out.append(np.asarray(rows, dtype=np.float32))
    return np.concatenate(out, axis=1)


def build(labels_dir, split_proteins, mode, feature_set):
    """{protein: (X, Y)} with the requested feature set."""
    data = {}
    for prot in split_proteins:
        z = np.load(Path(labels_dir) / f"{prot}.npz")
        nbr = np.load(Path(NEIGHBORS_DIR) / f"{prot}.npz") if NEIGHBORS_DIR else None
        Xs, Ys = [], []
        for r in (1, 2, 3):
            res = z[f"r{r}_{mode}_res"]
            if not len(res):
                continue
            Xfull = z[f"r{r}_res_X"]
            X = Xfull[res].copy()
            if feature_set in ("thr", "seqthr", "seqspatthr"):
                X = np.concatenate([X, thr_features(X, mode, z[f"r{r}_nbr_cnt"][res])], axis=1)
            if feature_set in ("seq", "seqthr", "seqspatthr"):
                X = np.concatenate([X, seq_features(Xfull, res)], axis=1)
            if feature_set in ("spat", "seqspatthr"):
                sub = {k: nbr[f"r{r}_{k}"] for k in
                       ("nbr8_ptr", "nbr8_idx", "nbr8_dist",
                        "nbr12_ptr", "nbr12_idx", "nbr12_dist")}
                X = np.concatenate([X, spat_features(Xfull, res, sub)], axis=1)
            Xs.append(X)
            Ys.append(z[f"r{r}_{mode}_y"])
        if Xs:
            data[prot] = (np.concatenate(Xs), np.concatenate(Ys))
    return data


def stack(data, proteins):
    Xs = [data[p][0] for p in proteins if p in data]
    Ys = [data[p][1] for p in proteins if p in data]
    return (np.concatenate(Xs), np.concatenate(Ys)) if Xs else (None, None)


def fit_predict(Xtr, ytr, Xte):
    if ytr.min() == ytr.max():
        return np.full(len(Xte), float(ytr.mean())), 0
    clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
    clf.fit(Xtr, ytr)
    buf = io.BytesIO()
    pickle.dump(clf, buf)
    return clf.predict_proba(Xte)[:, 1], len(buf.getvalue())


def macro(per_mode, part):
    vals = {"auprc": [], "auroc": [], "brier": [], "ece": []}
    for mode in MODES:
        for hns in HORIZONS_NS:
            c = per_mode[mode][part][str(hns)]
            for k in vals:
                if c[k] is not None:
                    vals[k].append(c[k])
    return {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}


def run_sep(labels_dir, split, sizes, feature_set, org):
    """org in {sep, pool_horizon}: returns list of per-size result dicts."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    out = []
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode, t0, mbytes = {}, time.time(), 0
        for mode in MODES:
            data = cache[mode]
            Xtr, Ytr = stack(data, train_prots)
            Xva, Yva = stack(data, val)
            Xte, Yte = stack(data, test)
            cells = {"n_train": int(len(Xtr)), "val": {}, "test": {}}
            preds = {}
            if org == "sep":
                for part, (Xx, Yy) in (("val", (Xva, Yva)), ("test", (Xte, Yte))):
                    preds[part] = []
                    for hi in range(6):
                        p, b = fit_predict(Xtr, Ytr[:, hi], Xx)
                        mbytes += b
                        preds[part].append(p)
            else:  # pool_horizon: one model, horizon as features
                def add_h(X, hi):
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh = np.zeros((len(X), 6), np.float32)
                    oh[:, hi] = 1.0
                    return np.concatenate([X, lh, oh], axis=1)
                Xall = np.concatenate([add_h(Xtr, hi) for hi in range(6)])
                yall = np.concatenate([Ytr[:, hi] for hi in range(6)])
                clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
                clf.fit(Xall, yall)
                buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
                for part, (Xx, Yy) in (("val", (Xva, Yva)), ("test", (Xte, Yte))):
                    preds[part] = [clf.predict_proba(add_h(Xx, hi))[:, 1] for hi in range(6)]
            for part, Yy in (("val", Yva), ("test", Yte)):
                for hi, hns in enumerate(HORIZONS_NS):
                    cells[part][str(hns)] = cell_metrics(Yy[:, hi], preds[part][hi])
            per_mode[mode] = cells
        res = {"size": size, "train_proteins": train_prots,
               "train_seconds": time.time() - t0, "model_size_bytes_total": int(mbytes),
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
               "per_mode": per_mode}
        out.append(res)
        print(f"done size={size}", flush=True)
    return out


def run_pool_mode(labels_dir, split, sizes, feature_set, org):
    """org in {pool_mode, pool_both}: modes pooled (and horizons for pool_both)."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": 0, "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0

        def assemble(prots, mode_subset):
            Xs, ys, ms, hs = [], [], [], []
            for mi, mode in enumerate(MODES):
                if mode not in mode_subset:
                    continue
                X, Y = stack(cache[mode], prots)
                if X is None:
                    continue
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    parts = [X, oh_m]
                    if org == "pool_both":
                        lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                        oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                        parts += [lh, oh_h]
                    Xs.append(np.concatenate(parts, axis=1))
                    ys.append(Y[:, hi]); ms.append(np.full(len(X), mi)); hs.append(np.full(len(X), hi))
            return (np.concatenate(Xs), np.concatenate(ys),
                    np.concatenate(ms), np.concatenate(hs))

        if org == "pool_mode":
            for hi in range(6):
                Xs, ys, ms, hs = [], [], [], []
                for mi, mode in enumerate(MODES):
                    X, Y = stack(cache[mode], train_prots)
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    Xs.append(np.concatenate([X, oh_m], axis=1)); ys.append(Y[:, hi])
                clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
                clf.fit(np.concatenate(Xs), np.concatenate(ys))
                buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
                for part, prots in (("val", val), ("test", test)):
                    for mi, mode in enumerate(MODES):
                        X, Y = stack(cache[mode], prots)
                        oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                        p = clf.predict_proba(np.concatenate([X, oh_m], axis=1))[:, 1]
                        per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], p)
                        per_mode[mode]["n_train"] = int(len(stack(cache[mode], train_prots)[0]))
        else:  # pool_both: one model
            Xall, yall, _, _ = assemble(train_prots, set(MODES))
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(Xall, yall)
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            for part, prots in (("val", val), ("test", test)):
                Xa, ya, ma, ha = assemble(prots, set(MODES))
                pa = clf.predict_proba(Xa)[:, 1]
                off = 0
                for mi, mode in enumerate(MODES):
                    X, Y = stack(cache[mode], prots)
                    for hi in range(6):
                        seg = pa[off:off + len(X)]; off += len(X)
                        per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
                    per_mode[mode]["n_train"] = int(len(stack(cache[mode], train_prots)[0]))
        res = {"size": size, "train_proteins": train_prots,
               "train_seconds": time.time() - t0, "model_size_bytes_total": int(mbytes),
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
               "per_mode": per_mode}
        out.append(res)
        print(f"done size={size}", flush=True)
    return out


CONFIGS = {
    # name: (feature_set, organisation)
    "A00_base_sep": ("base", "sep"),
    "A01_thr_sep": ("thr", "sep"),
    "A02_seq_sep": ("seq", "sep"),
    "A02b_seqthr_sep": ("seqthr", "sep"),
    "A02c_spat_sep": ("spat", "sep"),
    "A02d_seqspatthr_sep": ("seqspatthr", "sep"),
    "A03_pool_mode": ("seqthr", "pool_mode"),
    "A03_pool_horizon": ("seqthr", "pool_horizon"),
    "A03_pool_both": ("seqthr", "pool_both"),
    "A03b_pool_both_spat": ("seqspatthr", "pool_both"),
    "A03c_pool_horizon_spat": ("seqspatthr", "pool_horizon"),
}


def main():
    global NEIGHBORS_DIR
    labels_dir, split_path = sys.argv[1], sys.argv[2]
    names = sys.argv[3].split(",")
    sizes = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else [5, 10, 15, 20]
    if len(sys.argv) > 5:
        NEIGHBORS_DIR = sys.argv[5]
    split = json.loads(Path(split_path).read_text())
    for name in names:
        feature_set, org = CONFIGS[name]
        t0 = time.time()
        if org in ("sep", "pool_horizon"):
            results = run_sep(labels_dir, split, sizes, feature_set, org)
        else:
            results = run_pool_mode(labels_dir, split, sizes, feature_set, org)
        payload = {"config": name, "feature_set": feature_set, "organisation": org,
                   "model": "HistGradientBoosting, base MODEL_PARAMS",
                   "seconds_total": time.time() - t0, "sizes": results}
        print("CONFIG_RESULT " + json.dumps(payload), flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
