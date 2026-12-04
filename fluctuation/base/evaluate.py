"""揺らぎ族7現象の固定評価スクリプト (全担当共通の土台)。

使い方:
  python evaluate.py --labels data/labels --split split.json --out results.json
  python evaluate.py --labels data/labels --split split.json --sizes 5,10,15,20

- モデル: 静的特徴量18列 (時刻0の構造だけから計算) + HistGradientBoosting。
  現象ごと・予測時点ごとに別モデル (7 x 6 = 42モデル)。
- 主指標 AUPRC。AUROC、Brier スコア、ECE (等幅15ビン) も記録する。
- 学習タンパク質数の効果を見るため、学習用タンパク質の部分集合
  (5, 10, 15, 20 件、入れ子、順序は seed 12345 で固定) ごとに測る。
- 評価は検証用・評価用ともに行い、results.json に両方残す。
"""
import argparse
import io
import json
import pickle
import random
import resource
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


def load_mode(labels_dir, split_proteins, mode):
    """{protein split名: (X, Y)} を返す。Y は (n, 6)。"""
    data = {}
    for prot in split_proteins:
        z = np.load(Path(labels_dir) / f"{prot}.npz")
        Xs, Ys = [], []
        for r in (1, 2, 3):
            res = z[f"r{r}_{mode}_res"]
            if len(res):
                Xs.append(z[f"r{r}_res_X"][res])
                Ys.append(z[f"r{r}_{mode}_y"])
        if Xs:
            data[prot] = (np.concatenate(Xs), np.concatenate(Ys))
    return data


def stack(data, proteins):
    Xs = [data[p][0] for p in proteins if p in data]
    Ys = [data[p][1] for p in proteins if p in data]
    return (np.concatenate(Xs), np.concatenate(Ys)) if Xs else \
        (np.zeros((0, 18), np.float32), np.zeros((0, 6), np.uint8))


def run(labels_dir, split_path, sizes):
    import sklearn
    split = json.loads(Path(split_path).read_text())
    train_all, val, test = split["train"], split["val"], split["test"]
    order = train_all[:]
    random.Random(12345).shuffle(order)
    results = {
        "experiment": "fluctuation_base_baseline",
        "model": "HistGradientBoosting on static res_X (18 features), "
                 "one model per mode x horizon",
        "model_params": MODEL_PARAMS,
        "sklearn_version": sklearn.__version__,
        "split": {"train": train_all, "val": val, "test": test},
        "learning_curve_order": order,
        "horizons_ns": list(HORIZONS_NS),
        "modes": list(MODES),
        "sizes": {},
    }
    for size in sizes:
        train_prots = sorted(order[:size])
        per_mode = {}
        t_train0 = time.time()
        model_bytes = 0
        infer_time = 0.0
        for mode in MODES:
            data = load_mode(labels_dir, train_all + val + test, mode)
            Xtr, Ytr = stack(data, train_prots)
            Xva, Yva = stack(data, val)
            Xte, Yte = stack(data, test)
            cells = {"train_proteins": train_prots,
                     "n_train": int(len(Xtr)), "val": {}, "test": {}}
            for hi, hns in enumerate(HORIZONS_NS):
                ytr = Ytr[:, hi]
                clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
                if ytr.min() == ytr.max():
                    pred_va = np.full(len(Xva), float(ytr.mean()) if len(ytr) else 0.0)
                    pred_te = np.full(len(Xte), float(ytr.mean()) if len(ytr) else 0.0)
                else:
                    clf.fit(Xtr, ytr)
                    buf = io.BytesIO()
                    pickle.dump(clf, buf)
                    model_bytes += len(buf.getvalue())
                    t0 = time.time()
                    pred_te = clf.predict_proba(Xte)[:, 1] if len(Xte) else np.zeros(0)
                    infer_time += time.time() - t0
                    pred_va = clf.predict_proba(Xva)[:, 1] if len(Xva) else np.zeros(0)
                cells["val"][str(hns)] = cell_metrics(Yva[:, hi], pred_va)
                cells["test"][str(hns)] = cell_metrics(Yte[:, hi], pred_te)
            per_mode[mode] = cells
        train_time = time.time() - t_train0 - infer_time
        # 全体の平均 (現象 x 予測時点の単純平均、測れないセルは除く)
        def macro(per_mode, part):
            vals = {"auprc": [], "auroc": [], "brier": [], "ece": []}
            for mode in MODES:
                for hns in HORIZONS_NS:
                    c = per_mode[mode][part][str(hns)]
                    for k in vals:
                        if c[k] is not None:
                            vals[k].append(c[k])
            return {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}
        results["sizes"][str(size)] = {
            "train_proteins": train_prots,
            "train_seconds": train_time,
            "test_infer_seconds_all_models": infer_time,
            "model_size_bytes_total": int(model_bytes),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "macro_val": macro(per_mode, "val"),
            "macro_test": macro(per_mode, "test"),
            "per_mode": per_mode,
        }
        print(f"size={size} done macro_test={results['sizes'][str(size)]['macro_test']}",
              flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--split", default="split.json")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--sizes", default="5,10,15,20")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    results = run(args.labels, args.split, sizes)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
