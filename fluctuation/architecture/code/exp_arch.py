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


def ctx_features(Xfull, ca_xyz, n_rows):
    """Whole-protein context features, repeated for every candidate row."""
    rg = float(np.sqrt(((ca_xyz - ca_xyz.mean(axis=0)) ** 2).sum(axis=1).mean()))
    ctx = np.array([
        np.log1p(len(Xfull)), rg,
        Xfull[:, C_RSASA].mean(), Xfull[:, C_RSASA].std(),
        Xfull[:, C_LOC_R].mean(), Xfull[:, C_SS].mean(),
        Xfull[:, C_DEG8].mean(), Xfull[:, C_DEG10].mean(),
        float((Xfull[:, C_RSASA] >= 0.25).mean()),
        float((Xfull[:, C_RSASA] < 0.10).mean()),
    ], dtype=np.float32)
    return np.tile(ctx, (n_rows, 1))


REL_COLS = (C_RSASA, C_LOC_R, 2, 3, C_SS, 7)
_GNM_CACHE = {}


def gnm_fluct(ca):
    """Per-residue mean-square fluctuation from an elastic network model
    built on the time-0 C-alpha coordinates (10 A cutoff, pseudo-inverse
    of the Kirchhoff matrix). Cached per protein/replica."""
    key = (ca.shape[0], float(ca.sum()), float(ca[0, 0]))
    if key in _GNM_CACHE:
        return _GNM_CACHE[key]
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    adj = ((d < 10.0) & (d > 0)).astype(np.float64)
    K = -adj
    np.fill_diagonal(K, adj.sum(axis=1))
    w, v = np.linalg.eigh(K)
    keep = w > 1e-8
    fluct = ((v[:, keep] ** 2) / w[keep]).sum(axis=1)
    _GNM_CACHE[key] = fluct
    return fluct


def group_features(Xfull, res_idx, nbr):
    """For each candidate, how many other candidates of the same
    phenomenon are nearby in space, and what they look like. Candidate
    lists are defined from the time-0 structure alone, so this uses no
    future information. It targets collective phenomena, above all the
    two pocket phenomena, whose definition counts changed neighbours."""
    ptr, idx = nbr["nbr8_ptr"], nbr["nbr8_idx"]
    cand = set(int(r) for r in res_idx)
    rows = []
    for r in res_idx:
        j = [int(x) for x in idx[ptr[r]:ptr[r + 1]] if int(x) in cand]
        if j:
            nb = Xfull[j]
            rows.append([float(len(j)), float(nb[:, C_RSASA].mean()),
                         float(nb[:, C_LOC_R].mean()),
                         float(nb[:, C_SS].mean()),
                         float((nb[:, C_RSASA] > 0.25).mean())])
        else:
            rows.append([0.0, 0.0, 0.0, 0.0, 0.0])
    return np.asarray(rows, dtype=np.float32)


def gnm_features(Xfull, res_idx, ca, nbr):
    """Fluctuation features for the candidate residues."""
    fluct = gnm_fluct(ca)
    logf = np.log(fluct + 1e-12)
    ptr, idx = nbr["nbr8_ptr"], nbr["nbr8_idx"]
    rows = []
    for r in res_idx:
        j = idx[ptr[r]:ptr[r + 1]]
        rows.append([float(fluct[r]), float(logf[r]),
                     float((fluct < fluct[r]).mean()),
                     float(fluct[j].mean()) if len(j) else 0.0,
                     float(fluct[r] - fluct.mean()),
                     float(logf[r] - logf.mean())])
    return np.asarray(rows, dtype=np.float32)


def rel_features(Xfull, res_idx):
    """Value relative to the whole-protein distribution of the same
    replica: difference from the mean for a few key columns, plus the
    within-protein rank (percentile) of exposure and local exposure."""
    rows = []
    for r in res_idx:
        row = [float(Xfull[r, c] - Xfull[:, c].mean()) for c in REL_COLS]
        for c in (C_RSASA, C_LOC_R):
            row.append(float((Xfull[:, c] < Xfull[r, c]).mean()))
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def kernel_features(Xfull, res_idx, nbr):
    """Distance-weighted neighbourhood stats with two kernel widths."""
    ptr, idx, dist = nbr["nbr12_ptr"], nbr["nbr12_idx"], nbr["nbr12_dist"]
    rows = []
    for r in res_idx:
        j = idx[ptr[r]:ptr[r + 1]]
        d = dist[ptr[r]:ptr[r + 1]]
        row = []
        for scale in (3.0, 6.0):
            if len(j):
                w = np.exp(-d / scale)
                nb = Xfull[j]
                row += [float(w.sum()),
                        float((w * nb[:, C_RSASA]).sum() / w.sum()),
                        float((w * nb[:, C_SS]).sum() / w.sum()),
                        float((w * nb[:, C_LOC_R]).sum() / w.sum())]
            else:
                row += [0.0, 0.0, 0.0, 0.0]
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def bin_features(Xfull, res_idx, nbr):
    """Distance-binned spatial features from the 12-angstrom CSR list."""
    ptr, idx, dist = nbr["nbr12_ptr"], nbr["nbr12_idx"], nbr["nbr12_dist"]
    edges = [(0.0, 6.0), (6.0, 8.0), (8.0, 10.0), (10.0, 12.01)]
    rows = []
    for r in res_idx:
        j = idx[ptr[r]:ptr[r + 1]]
        d = dist[ptr[r]:ptr[r + 1]]
        row = []
        for lo, hi in edges:
            m = (d >= lo) & (d < hi)
            if m.any():
                nb = Xfull[j[m]]
                row += [float(m.sum()), float(nb[:, C_RSASA].mean()),
                        float(nb[:, C_SS].mean()), float(nb[:, C_RSASA].std())]
            else:
                row += [0.0, 0.0, 0.0, 0.0]
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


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
            if feature_set in ("thr", "seqthr", "seqspatthr", "seqspatthr_ctx",
                               "seqspatthr_bins", "full", "spatfull", "fullk", "fullr",
                               "fullg", "fullgrp"):
                X = np.concatenate([X, thr_features(X, mode, z[f"r{r}_nbr_cnt"][res])], axis=1)
            if feature_set in ("seq", "seqthr", "seqspatthr", "seqspatthr_ctx",
                               "seqspatthr_bins", "full", "fullk", "fullr", "fullg",
                               "fullgrp"):
                X = np.concatenate([X, seq_features(Xfull, res)], axis=1)
            if feature_set in ("spat", "seqspatthr", "seqspatthr_ctx",
                               "seqspatthr_bins", "full", "spatfull", "fullk", "fullr",
                               "fullg", "fullgrp"):
                sub = {k: nbr[f"r{r}_{k}"] for k in
                       ("nbr8_ptr", "nbr8_idx", "nbr8_dist",
                        "nbr12_ptr", "nbr12_idx", "nbr12_dist")}
                X = np.concatenate([X, spat_features(Xfull, res, sub)], axis=1)
            if feature_set in ("seqspatthr_bins", "full", "spatfull", "fullk", "fullr",
                               "fullg", "fullgrp"):
                sub = {k: nbr[f"r{r}_{k}"] for k in
                       ("nbr12_ptr", "nbr12_idx", "nbr12_dist")}
                X = np.concatenate([X, bin_features(Xfull, res, sub)], axis=1)
            if feature_set == "fullk":
                sub = {k: nbr[f"r{r}_{k}"] for k in
                       ("nbr12_ptr", "nbr12_idx", "nbr12_dist")}
                X = np.concatenate([X, kernel_features(Xfull, res, sub)], axis=1)
            if feature_set == "fullr":
                X = np.concatenate([X, rel_features(Xfull, res)], axis=1)
            if feature_set == "fullg":
                sub8 = {k: nbr[f"r{r}_{k}"] for k in
                        ("nbr8_ptr", "nbr8_idx", "nbr8_dist")}
                X = np.concatenate([X, gnm_features(Xfull, res, nbr[f"r{r}_ca_xyz"], sub8)],
                                   axis=1)
            if feature_set == "fullgrp":
                sub8 = {k: nbr[f"r{r}_{k}"] for k in
                        ("nbr8_ptr", "nbr8_idx", "nbr8_dist")}
                X = np.concatenate([X, group_features(Xfull, res, sub8)], axis=1)
            if feature_set in ("seqspatthr_ctx", "full", "spatfull", "fullk", "fullr",
                               "fullg", "fullgrp"):
                X = np.concatenate([X, ctx_features(Xfull, nbr[f"r{r}_ca_xyz"], len(res))], axis=1)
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


GROUPS = {
    "sasa": ("sasa_expose", "sasa_bury", "pocket_open", "pocket_close"),
    "ss": ("ss_form", "ss_diss"),
    "rot": ("rot_flip",),
}


def make_learner(learner):
    if learner == "hgb":
        return HistGradientBoostingClassifier(**MODEL_PARAMS)
    if learner == "hgb2":
        params = dict(MODEL_PARAMS); params["random_state"] = 777
        return HistGradientBoostingClassifier(**params)
    if learner == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, C=1.0))
    if learner == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=200, min_samples_leaf=20,
                                    n_jobs=2, random_state=20261204)
    if learner == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64,),
                                           max_iter=150, early_stopping=False,
                                           random_state=20261204))
    raise ValueError(learner)


def run_round2(labels_dir, split, sizes, feature_set, org):
    """Round 2 organisations.

    - pool_group: one model per observable group (sasa / ss / rot),
      modes and horizons pooled inside the group.
    - pool_both_w: one model for everything, with a sample weight that
      balances each mode x horizon cell and its positive/negative counts.
    - pool_both_logreg / pool_both_et: one model for everything with a
      different learner (logistic regression / extra trees).
    """
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    learner = {"pool_both_logreg": "logreg", "pool_both_et": "et",
               "pool_both_mlp": "mlp"}.get(org, "hgb")
    weighted = org == "pool_both_w"
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(cache[m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0

        def assemble(prots, mode_list):
            Xs, ys = [], []
            for mode in mode_list:
                mi = MODES.index(mode)
                X, Y = stack(cache[mode], prots)
                if X is None:
                    continue
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            return np.concatenate(Xs), np.concatenate(ys)

        def weights_for(mode_list, prots):
            ws = []
            cells = []
            for mode in mode_list:
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    cells.append((len(X), Y[:, hi]))
            mean_n = np.mean([c[0] for c in cells])
            for n, y in cells:
                pos = max(int(y.sum()), 1)
                neg = max(int((1 - y).sum()), 1)
                w = np.where(y == 1, (n / (2.0 * pos)), (n / (2.0 * neg)))
                ws.append(w * (mean_n / n))
            return np.concatenate(ws)

        if org == "pool_group":
            group_list = list(GROUPS.values())
        else:
            group_list = [MODES]
        for mode_list in group_list:
            Xall, yall = assemble(train_prots, mode_list)
            clf = make_learner(learner)
            if weighted:
                clf.fit(Xall, yall, **({"sample_weight": weights_for(mode_list, train_prots)}
                                       if learner == "hgb" else {}))
            else:
                clf.fit(Xall, yall)
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            for part, prots in (("val", val), ("test", test)):
                Xa, _ = assemble(prots, mode_list)
                pa = clf.predict_proba(Xa)[:, 1]
                off = 0
                for mode in mode_list:
                    X, Y = stack(cache[mode], prots)
                    for hi in range(6):
                        seg = pa[off:off + len(X)]; off += len(X)
                        per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        res = {"size": size, "train_proteins": train_prots,
               "train_seconds": time.time() - t0, "model_size_bytes_total": int(mbytes),
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
               "per_mode": per_mode}
        out.append(res)
        print(f"done size={size}", flush=True)
    return out


def run_ens(labels_dir, split, sizes, feature_set):
    """A06: average of the pooled HistGradientBoosting and ExtraTrees models."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(cache[m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0

        def assemble(prots):
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            return np.concatenate(Xs), np.concatenate(ys)

        Xall, yall = assemble(train_prots)
        models = [make_learner("hgb"), make_learner("et")]
        for clf in models:
            clf.fit(Xall, yall)
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
        for part, prots in (("val", val), ("test", test)):
            Xa, _ = assemble(prots)
            pa = np.mean([clf.predict_proba(Xa)[:, 1] for clf in models], axis=0)
            off = 0
            for mode in MODES:
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def run_ens3(labels_dir, split, sizes, combos=None, caches_needed=("full", "spatfull")):
    """A15: average of three pooled models - HistGradientBoosting on the
    full feature set, HistGradientBoosting without the sequence
    distribution, and ExtraTrees on the full feature set.
    A16 reuses this with a fourth model on the kernel feature set."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    caches = {fs: {m: build(labels_dir, train_all + val + test, m, fs) for m in MODES}
              for fs in caches_needed}
    if combos is None:
        combos = [("full", "hgb"), ("spatfull", "hgb"), ("full", "et")]
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(caches["full"][m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0
        models = {}
        for fs, learner in combos:
            cache = caches[fs]
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], train_prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            clf = make_learner(learner)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            models[(fs, learner)] = clf
        for part, prots in (("val", val), ("test", test)):
            all_preds = []
            for fs, learner in combos:
                cache = caches[fs]
                Xs = []
                for mi, mode in enumerate(MODES):
                    X, Y = stack(cache[mode], prots)
                    for hi in range(6):
                        oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                        lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                        oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                        Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                all_preds.append(models[(fs, learner)].predict_proba(np.concatenate(Xs))[:, 1])
            pa = np.mean(all_preds, axis=0)
            off = 0
            for mode in MODES:
                X, Y = stack(caches["full"][mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def run_wens(labels_dir, split, sizes):
    """A23: the four A16 models averaged with weights from each member's
    validation AUPRC (not the evaluation data)."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    combos = [("full", "hgb"), ("spatfull", "hgb"), ("full", "et"), ("fullk", "hgb")]
    caches = {fs: {m: build(labels_dir, train_all + val + test, m, fs) for m in MODES}
              for fs in ("full", "spatfull", "fullk")}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(caches["full"][m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0
        models = {}
        for fs, learner in combos:
            cache = caches[fs]
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], train_prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            clf = make_learner(learner)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            models[(fs, learner)] = clf

        def member_probs(clf, fs, prots):
            cache = caches[fs]
            Xs = []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
            return clf.predict_proba(np.concatenate(Xs))[:, 1]

        def cell_auprc(prots, pa):
            off = 0
            vals = []
            for mode in MODES:
                X, Y = stack(caches["full"][mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    vals.append(cell_metrics(Y[:, hi], seg)["auprc"])
            return float(np.mean([v for v in vals if v is not None]))

        w = np.array([cell_auprc(val, member_probs(models[c], c[0], val)) for c in combos])
        w = np.clip(w, 0.05, None); w = w / w.sum()
        for part, prots in (("val", val), ("test", test)):
            pa = sum(wi * member_probs(models[c], c[0], prots)
                     for wi, c in zip(w, combos))
            off = 0
            for mode in MODES:
                X, Y = stack(caches["full"][mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "weights": [float(x) for x in w],
                    "per_mode": per_mode})
        print(f"done size={size} weights={np.round(w, 3)}", flush=True)
    return out


def _pooled_rows(cache, prots, horizons):
    Xs, ys = [], []
    for mi, mode in enumerate(MODES):
        X, Y = stack(cache[mode], prots)
        for hi in horizons:
            oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
            lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
            oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
            Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
            ys.append(Y[:, hi])
    return np.concatenate(Xs), np.concatenate(ys)


def run_cascade(labels_dir, split, sizes, feature_set):
    """A27: stage 1 predicts the 1 ns probability from the time-0
    features; stage 2 (pooled over all horizons) receives that
    probability as an extra input. Training-row stage-1 predictions
    are made by protein 5-fold cross-fitting so a row's own label
    never leaks into its stage-1 input."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}

    def rows_1ns(prots):
        return _pooled_rows(cache, prots, (0,))

    def rows_all(prots, p1_by_mode):
        Xs, ys = [], []
        for mi, mode in enumerate(MODES):
            X, Y = stack(cache[mode], prots)
            for hi in range(6):
                oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                Xs.append(np.concatenate([X, oh_m, lh, oh_h,
                                          p1_by_mode[mi].reshape(-1, 1)], axis=1))
                ys.append(Y[:, hi])
        return np.concatenate(Xs), np.concatenate(ys)

    def p1_for(clf, prots):
        X1, _ = rows_1ns(prots)
        pa = clf.predict_proba(X1)[:, 1]
        out = []
        off = 0
        for mode in MODES:
            n = len(stack(cache[mode], prots)[0])
            out.append(pa[off:off + n]); off += n
        return out

    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(cache[m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0
        Xtr, ytr = rows_1ns(train_prots)
        stage1_full = HistGradientBoostingClassifier(**MODEL_PARAMS)
        stage1_full.fit(Xtr, ytr)
        buf = io.BytesIO(); pickle.dump(stage1_full, buf); mbytes += len(buf.getvalue())
        # Cross-fitted stage-1 predictions for the training rows.
        folds = [train_prots[i::5] for i in range(5)]
        p1_cf = []
        for mi, mode in enumerate(MODES):
            p1_cf.append(np.zeros(len(stack(cache[mode], train_prots)[0]), np.float32))
        for fi in range(5):
            held = set(folds[fi])
            rest = [p for p in train_prots if p not in held]
            if not rest:
                continue
            Xf, yf = rows_1ns(rest)
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(Xf, yf)
            p1h = p1_for(clf, train_prots)
            for mi, mode in enumerate(MODES):
                X, _ = stack(cache[mode], train_prots)
                # rows of held-out proteins inside this mode block
                sel = np.zeros(len(X), bool)
                cum = 0
                for p in train_prots:
                    n = len(stack(cache[mode], [p])[0])
                    if p in held:
                        sel[cum:cum + n] = True
                    cum += n
                p1_cf[mi][sel] = p1h[mi][sel]
        X2, y2 = rows_all(train_prots, p1_cf)
        stage2 = HistGradientBoostingClassifier(**MODEL_PARAMS)
        stage2.fit(X2, y2)
        buf = io.BytesIO(); pickle.dump(stage2, buf); mbytes += len(buf.getvalue())
        for part, prots in (("val", val), ("test", test)):
            p1p = p1_for(stage1_full, prots)
            X2p, _ = rows_all(prots, p1p)
            pa = stage2.predict_proba(X2p)[:, 1]
            off = 0
            for mode in MODES:
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def run_bag(labels_dir, split, sizes, feature_set, n_bags=5):
    """A21: pooled model trained on bootstrap resamples of the training
    protein list (sampling proteins with replacement), averaged over
    bags. Targets protein-level variance, which dominates with few
    training proteins."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        rng = random.Random(20261204 + size)
        bags = [[rng.choice(train_prots) for _ in range(size)] for _ in range(n_bags)]
        per_mode = {m: {"n_train": int(len(stack(cache[m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0
        models = []
        for bag in bags:
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], bag)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            models.append(clf)
        for part, prots in (("val", val), ("test", test)):
            Xs = []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
            Xe = np.concatenate(Xs)
            pa = np.mean([c.predict_proba(Xe)[:, 1] for c in models], axis=0)
            off = 0
            for mode in MODES:
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def run_pool_split(labels_dir, split, sizes, feature_set):
    """A20: like pool_both but with two models, one for the short
    horizons (1/5/10 ns) and one for the long horizons (30/50/90 ns)."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    groups = ((0, 1, 2), (3, 4, 5))
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(cache[m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0
        models = {}
        for gi, hs in enumerate(groups):
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], train_prots)
                for hi in hs:
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            models[gi] = clf
        for part, prots in (("val", val), ("test", test)):
            preds = {}
            for gi, hs in enumerate(groups):
                Xs = []
                for mi, mode in enumerate(MODES):
                    X, Y = stack(cache[mode], prots)
                    for hi in hs:
                        oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                        lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                        oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                        Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                preds[gi] = models[gi].predict_proba(np.concatenate(Xs))[:, 1]
            offs = {0: 0, 1: 0}
            for mode in MODES:
                X, Y = stack(cache[mode], prots)
                for gi, hs in enumerate(groups):
                    for hi in hs:
                        seg = preds[gi][offs[gi]:offs[gi] + len(X)]; offs[gi] += len(X)
                        per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def run_cal(labels_dir, split, sizes):
    """A19: A14's two pooled models, plus a per-phenomenon/per-horizon
    Platt calibration fitted on the validation proteins only. The
    calibration is monotone within each cell, so AUPRC is unchanged by
    construction; Brier and ECE are what can improve."""
    from sklearn.linear_model import LogisticRegression
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    caches = {fs: {m: build(labels_dir, train_all + val + test, m, fs) for m in MODES}
              for fs in ("full", "spatfull")}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        t0, mbytes = time.time(), 0
        models = {}
        for fs, cache in caches.items():
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], train_prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            models[fs] = clf

        def avg_probs(prots):
            all_preds = []
            for fs, cache in caches.items():
                Xs = []
                for mi, mode in enumerate(MODES):
                    X, Y = stack(cache[mode], prots)
                    for hi in range(6):
                        oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                        lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                        oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                        Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                all_preds.append(models[fs].predict_proba(np.concatenate(Xs))[:, 1])
            return np.mean(all_preds, axis=0)

        pv = avg_probs(val)
        cals = {}
        off = 0
        for mode in MODES:
            X, Y = stack(caches["full"][mode], val)
            for hi in range(6):
                seg = pv[off:off + len(X)]; off += len(X)
                eps = 1e-6
                z = np.log(np.clip(seg, eps, 1 - eps) / (1 - np.clip(seg, eps, 1 - eps)))
                lr = LogisticRegression(C=1.0, max_iter=200)
                lr.fit(z.reshape(-1, 1), Y[:, hi])
                cals[(mode, hi)] = lr
        per_mode = {m: {"n_train": int(len(stack(caches["full"][m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        unc_mode = {m: {"test": {}} for m in MODES}
        for part, prots in (("val", val), ("test", test)):
            pa = avg_probs(prots)
            off = 0
            for mode in MODES:
                X, Y = stack(caches["full"][mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    if part == "test":
                        unc_mode[mode]["test"][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
                    eps = 1e-6
                    z = np.log(np.clip(seg, eps, 1 - eps) / (1 - np.clip(seg, eps, 1 - eps)))
                    pc = cals[(mode, hi)].predict_proba(z.reshape(-1, 1))[:, 1]
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], pc)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "macro_test_uncalibrated": macro(unc_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def run_ens_feat(labels_dir, split, sizes):
    """A14: average of two pooled models trained on different feature sets
    (full, which includes the sequence distribution, and spatfull, which
    does not). Their per-phenomenon strengths differ, notably for the two
    pocket phenomena."""
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    caches = {fs: {m: build(labels_dir, train_all + val + test, m, fs) for m in MODES}
              for fs in ("full", "spatfull")}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {m: {"n_train": int(len(stack(caches["full"][m], train_prots)[0])),
                        "val": {}, "test": {}} for m in MODES}
        t0, mbytes = time.time(), 0
        models = {}
        for fs, cache in caches.items():
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], train_prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue())
            models[fs] = clf
        for part, prots in (("val", val), ("test", test)):
            preds = {}
            for fs, cache in caches.items():
                Xs = []
                for mi, mode in enumerate(MODES):
                    X, Y = stack(cache[mode], prots)
                    for hi in range(6):
                        oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                        lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                        oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                        Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                preds[fs] = models[fs].predict_proba(np.concatenate(Xs))[:, 1]
            pa = np.mean(list(preds.values()), axis=0)
            off = 0
            for mode in MODES:
                X, Y = stack(caches["full"][mode], prots)
                for hi in range(6):
                    seg = pa[off:off + len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])] = cell_metrics(Y[:, hi], seg)
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
        print(f"done size={size}", flush=True)
    return out


def _pooled_probs(clf, Xrows):
    """Predictions of a pooled model for given rows under all modes/horizons.

    Returns an array (n_rows, 7, 6)."""
    n = len(Xrows)
    out = np.zeros((n, 7, 6), dtype=np.float64)
    for mi in range(7):
        for hi in range(6):
            oh_m = np.zeros((n, 7), np.float32); oh_m[:, mi] = 1.0
            lh = np.full((n, 1), np.log1p(HORIZONS_NS[hi]), np.float32)
            oh_h = np.zeros((n, 6), np.float32); oh_h[:, hi] = 1.0
            Xin = np.concatenate([Xrows, oh_m, lh, oh_h], axis=1)
            out[:, mi, hi] = clf.predict_proba(Xin)[:, 1]
    return out


def run_stack(labels_dir, split, sizes, feature_set):
    """A07: two-stage stacking.

    Stage 1 is the pooled model (all modes and horizons in one model).
    Its predictions for a candidate residue under every mode and horizon
    (7 x 6 values) are appended as features, and stage 2 trains one
    HistGradientBoosting model per mode x horizon on the original
    features plus those 42 values. Stage-1 predictions for the training
    proteins are made with 5-fold protein-level cross-fitting, so a
    protein's own labels never enter its stage-1 features.
    """
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    cache = {m: build(labels_dir, train_all + val + test, m, feature_set) for m in MODES}
    out = []
    for size in sizes:
        train_prots = sorted(order[:size])
        t0, mbytes = time.time(), 0

        def assemble(prots):
            Xs, ys = [], []
            for mi, mode in enumerate(MODES):
                X, Y = stack(cache[mode], prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 7), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS_NS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                    ys.append(Y[:, hi])
            return np.concatenate(Xs), np.concatenate(ys)

        def fit_pooled(prots):
            Xa, ya = assemble(prots)
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(Xa, ya)
            return clf

        # stage-1 features for train proteins via protein-level cross-fitting
        folds = [train_prots[i::5] for i in range(5)]
        stage1_train = {}
        for f in folds:
            rest = [p for p in train_prots if p not in f]
            clf_f = fit_pooled(rest)
            for mode in MODES:
                X, Y = stack(cache[mode], f)
                stage1_train.setdefault(mode, {})[tuple(f)] = _pooled_probs(clf_f, X)
        clf_full = fit_pooled(train_prots)
        buf = io.BytesIO(); pickle.dump(clf_full, buf); mbytes += len(buf.getvalue())

        def stage1_for(mode, prots, is_train):
            if is_train:
                # rebuild in the order of `prots` stacking
                rows = []
                prot_rows = {p: stack(cache[mode], [p])[0] for p in prots}
                fold_map = {}
                for f in folds:
                    Xf, _ = stack(cache[mode], f)
                    fold_map[tuple(f)] = (stage1_train[mode][tuple(f)], Xf)
                offset = {}
                for f in folds:
                    off = 0
                    for p in f:
                        offset[p] = (tuple(f), off, off + len(prot_rows[p]))
                        off += len(prot_rows[p])
                for p in prots:
                    key, a, b = offset[p]
                    rows.append(fold_map[key][0][a:b])
                return np.concatenate(rows)
            X, Y = stack(cache[mode], prots)
            return _pooled_probs(clf_full, X)

        per_mode = {}
        for mode in MODES:
            Xtr, Ytr = stack(cache[mode], train_prots)
            Xva, Yva = stack(cache[mode], val)
            Xte, Yte = stack(cache[mode], test)
            Ptr = stage1_for(mode, train_prots, True).reshape(len(Xtr), -1)
            Pva = stage1_for(mode, val, False).reshape(len(Xva), -1)
            Pte = stage1_for(mode, test, False).reshape(len(Xte), -1)
            cells = {"n_train": int(len(Xtr)), "val": {}, "test": {}}
            for hi, hns in enumerate(HORIZONS_NS):
                p_te, b = fit_predict(np.concatenate([Xtr, Ptr], axis=1), Ytr[:, hi],
                                      np.concatenate([Xte, Pte], axis=1))
                p_va, b2 = fit_predict(np.concatenate([Xtr, Ptr], axis=1), Ytr[:, hi],
                                       np.concatenate([Xva, Pva], axis=1))
                mbytes += b
                cells["val"][str(hns)] = cell_metrics(Yva[:, hi], p_va)
                cells["test"][str(hns)] = cell_metrics(Yte[:, hi], p_te)
            per_mode[mode] = cells
        out.append({"size": size, "train_proteins": train_prots,
                    "train_seconds": time.time() - t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "macro_val": macro(per_mode, "val"), "macro_test": macro(per_mode, "test"),
                    "per_mode": per_mode})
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
    # Round 2
    "A04_pool_group": ("seqspatthr", "pool_group"),
    "A05_pool_both_w": ("seqspatthr", "pool_both_w"),
    "A05_pool_both_logreg": ("seqspatthr", "pool_both_logreg"),
    "A05_pool_both_et": ("seqspatthr", "pool_both_et"),
    # Round 3
    "A06_ens": ("seqspatthr", "ens"),
    "A07_stack": ("seqspatthr", "stack"),
    # Round 4
    "A08_pool_both_ctx": ("seqspatthr_ctx", "pool_both"),
    "A09_pool_both_bins": ("seqspatthr_bins", "pool_both"),
    "A08b_pool_both_full": ("full", "pool_both"),
    "A10_pool_both_mlp": ("seqspatthr", "pool_both_mlp"),
    # Round 5
    "A10b_pool_full_mlp": ("full", "pool_both_mlp"),
    "A11_ens_full": ("full", "ens"),
    "A12_pool_spatfull": ("spatfull", "pool_both"),
    # Round 6/7
    "A13_pool_fullk": ("fullk", "pool_both"),
    "A14_ens_feat": ("full", "ens_feat"),
    # Round 8
    "A15_ens3": ("full", "ens3"),
    # Round 9
    "A16_ens4": ("full", "ens4"),
    # Round 10
    "A17_pool_fullr": ("fullr", "pool_both"),
    # Round 11
    "A18_ens5": ("full", "ens5"),
    # Round 12
    "A19_cal": ("full", "cal"),
    # Round 13
    "A20_pool_split": ("full", "pool_split"),
    # Round 14
    "A21_bag": ("full", "bag"),
    # Round 15
    "A22_ens5r": ("full", "ens5r"),
    # Round 16
    "A23_wens": ("full", "wens"),
    # Round 17
    "A24_pool_fullg": ("fullg", "pool_both"),
    # Round 18
    "A25_ens_gnm": ("full", "ens_gnm"),
    # Round 19
    "A26_pool_fullgrp": ("fullgrp", "pool_both"),
    # Round 20
    "A27_cascade": ("full", "cascade"),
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
        elif org in ("pool_group", "pool_both_w", "pool_both_logreg", "pool_both_et",
                     "pool_both_mlp"):
            results = run_round2(labels_dir, split, sizes, feature_set, org)
        elif org == "ens":
            results = run_ens(labels_dir, split, sizes, feature_set)
        elif org == "ens_feat":
            results = run_ens_feat(labels_dir, split, sizes)
        elif org == "ens3":
            results = run_ens3(labels_dir, split, sizes)
        elif org == "ens4":
            results = run_ens3(labels_dir, split, sizes,
                                combos=[("full", "hgb"), ("spatfull", "hgb"),
                                        ("full", "et"), ("fullk", "hgb")],
                                caches_needed=("full", "spatfull", "fullk"))
        elif org == "cal":
            results = run_cal(labels_dir, split, sizes)
        elif org == "pool_split":
            results = run_pool_split(labels_dir, split, sizes, feature_set)
        elif org == "bag":
            results = run_bag(labels_dir, split, sizes, feature_set)
        elif org == "cascade":
            results = run_cascade(labels_dir, split, sizes, feature_set)
        elif org == "wens":
            results = run_wens(labels_dir, split, sizes)
        elif org == "ens_gnm":
            results = run_ens3(labels_dir, split, sizes,
                                combos=[("full", "hgb"), ("fullg", "hgb")],
                                caches_needed=("full", "fullg"))
        elif org == "ens5r":
            results = run_ens3(labels_dir, split, sizes,
                                combos=[("full", "hgb"), ("spatfull", "hgb"),
                                        ("full", "et"), ("fullk", "hgb"),
                                        ("fullr", "hgb")],
                                caches_needed=("full", "spatfull", "fullk", "fullr"))
        elif org == "ens5":
            results = run_ens3(labels_dir, split, sizes,
                                combos=[("full", "hgb"), ("full", "hgb2"),
                                        ("spatfull", "hgb"), ("full", "et"),
                                        ("fullk", "hgb")],
                                caches_needed=("full", "spatfull", "fullk"))
        elif org == "stack":
            results = run_stack(labels_dir, split, sizes, feature_set)
        else:
            results = run_pool_mode(labels_dir, split, sizes, feature_set, org)
        payload = {"config": name, "feature_set": feature_set, "organisation": org,
                   "model": "HistGradientBoosting, base MODEL_PARAMS",
                   "seconds_total": time.time() - t0, "sizes": results}
        print("CONFIG_RESULT " + json.dumps(payload), flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
