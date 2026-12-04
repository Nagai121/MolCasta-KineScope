"""R007: pocket-only pooled learning.

Two pooled HistGradientBoosting models (architecture 'full' and 'spatfull'
feature sets, probability average, A14-style) trained on the two pocket
phenomena only (open/close x 6 horizons pooled, mode one-hot over the
two pocket modes). Two arms, run in one process:
  R007a control: architecture features only.
  R007b: architecture features + rigid cross-body 10 (R002's between-body
         quantities; the rigid25 body-internal quantities are NOT used).
Comparison targets (same split/protocol, per-mode averages over horizons):
A14 pocket_open 0.105 / pocket_close 0.165 at 20; R004 0.088 / 0.177;
R005 0.069 / 0.141. All inputs are t=0 only.
"""
import io, json, pickle, random, resource, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import exp_combo as C
import exp_rigid as R

POCKET = ("pocket_open", "pocket_close")
HORIZONS = R.HORIZONS_NS; MODEL_PARAMS = R.MODEL_PARAMS

def pocket_cache(feature_set, kind):
    full = C.arch_with_extra(feature_set, kind)
    return {m: full[m] for m in POCKET}

def run_pocket_ens(caches, sizes, tag):
    out = []
    for size in sizes:
        train_prots = sorted(C.ORDER[:size])
        per_mode = {m: {"n_train": int(len(C.stack(caches[list(caches)[0]][m], train_prots)[0])), "val": {}, "test": {}} for m in POCKET}
        t0 = time.time(); mbytes = 0; models = {}
        for label, cache in caches.items():
            Xs, ys = [], []
            for mi, mode in enumerate(POCKET):
                X, Y = C.stack(cache[mode], train_prots)
                for hi in range(6):
                    oh_m = np.zeros((len(X), 2), np.float32); oh_m[:, mi] = 1.0
                    lh = np.full((len(X), 1), np.log1p(HORIZONS[hi]), np.float32)
                    oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                    Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1)); ys.append(Y[:, hi])
            clf = HistGradientBoostingClassifier(**MODEL_PARAMS)
            clf.fit(np.concatenate(Xs), np.concatenate(ys))
            buf = io.BytesIO(); pickle.dump(clf, buf); mbytes += len(buf.getvalue()); models[label] = clf
        for part, prots in (("val", C.VAL), ("test", C.TEST)):
            preds = {}
            for label, cache in caches.items():
                Xs = []
                for mi, mode in enumerate(POCKET):
                    X, Y = C.stack(cache[mode], prots)
                    for hi in range(6):
                        oh_m = np.zeros((len(X), 2), np.float32); oh_m[:, mi] = 1.0
                        lh = np.full((len(X), 1), np.log1p(HORIZONS[hi]), np.float32)
                        oh_h = np.zeros((len(X), 6), np.float32); oh_h[:, hi] = 1.0
                        Xs.append(np.concatenate([X, oh_m, lh, oh_h], axis=1))
                preds[label] = models[label].predict_proba(np.concatenate(Xs))[:, 1]
            pa = np.mean(list(preds.values()), axis=0); off = 0
            for mode in POCKET:
                X, Y = C.stack(caches[list(caches)[0]][mode], prots)
                for hi in range(6):
                    seg = pa[off:off+len(X)]; off += len(X)
                    per_mode[mode][part][str(HORIZONS[hi])] = R.cell_metrics(Y[:, hi], seg)
        def macro(part):
            vals = {"auprc": [], "auroc": [], "brier": [], "ece": []}
            for mode in POCKET:
                for h in HORIZONS:
                    c = per_mode[mode][part][str(h)]
                    for k in vals:
                        if c[k] is not None: vals[k].append(c[k])
            return {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}
        out.append({"size": size, "train_proteins": train_prots, "train_seconds": time.time()-t0,
                    "model_size_bytes_total": int(mbytes),
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0,
                    "macro_val": macro("val"), "macro_test": macro("test"), "per_mode": per_mode})
        print(f"{tag} size={size} macro_test={out[-1]['macro_test']}", flush=True)
    return out

def main():
    sizes = [5, 10, 15, 20]
    arms = {}
    print("building control caches", flush=True)
    caches_a = {"full": pocket_cache("full", "none"), "spatfull": pocket_cache("spatfull", "none")}
    arms["R007a_pocket_only_arch"] = {"description": "Pocket-only pooled ensemble (full+spatfull), architecture features only (control).",
                                      "sizes": run_pocket_ens(caches_a, sizes, "R007a")}
    print("building cross caches", flush=True)
    caches_b = {"full+cross": pocket_cache("full", "cross"), "spatfull+cross": pocket_cache("spatfull", "cross")}
    arms["R007b_pocket_only_arch_cross"] = {"description": "Pocket-only pooled ensemble, architecture features + rigid cross-body 10.",
                                           "sizes": run_pocket_ens(caches_b, sizes, "R007b")}
    for name, payload in arms.items():
        payload.update({"experiment": name, "model_params": MODEL_PARAMS,
                        "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
                        "learning_curve_order": C.ORDER, "horizons_ns": list(HORIZONS),
                        "modes": list(POCKET)})
        out = Path(__file__).parent.parent / f"results_{name.split('_')[0].lower()}.json"
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False)); print("wrote", out)

if __name__ == "__main__":
    main()
