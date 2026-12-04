"""Combination experiments (R003-R005), same fixed split/protocol as base.

R003: separate models (per mode x horizon), features = base18 + feat59 (all)
      + rigid35 (R001 rigid25 + R002 cross-body10).
R004: A14-style ensemble (two pooled HistGradientBoosting models on the
      architecture 'full' and 'spatfull' feature sets, probability average),
      with rigid35 added to both feature sets.
R005: A14-style ensemble with feat59 AND rigid35 added to both feature sets.
All inputs are t=0 only.
"""
import argparse, io, json, pickle, random, resource, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home()/"workspace/fluctuation-research/work/architecture/src"))
import exp_rigid as R
import exp_rigid2 as R2
import exp_arch as A

MODES = R.MODES; HORIZONS_NS = R.HORIZONS_NS; MODEL_PARAMS = R.MODEL_PARAMS
BASE = R.BASE
A.NEIGHBORS_DIR = str(BASE/"data/neighbors")

_LOAD2_CACHE={}
def load2_cached(prot):
    if prot not in _LOAD2_CACHE: _LOAD2_CACHE[prot]=R2.load2(prot)
    return _LOAD2_CACHE[prot]

def extra_rows(prot, mode, kind):
    """Per-mode candidate rows for extras, in the same replica order as
    exp_arch.build / base load_mode. kind in {'rigid','feat59','both'}."""
    zl = np.load(BASE/"data/labels"/f"{prot}.npz")
    _, reps_rigid = load2_cached(prot)          # 53 = base18 + rigid35
    zf = np.load(R.FEAT/f"{prot}.npz")
    Xs, Ys = [], []
    for r in (1,2,3):
        res = zl[f"r{r}_{mode}_res"]
        if not len(res): continue
        parts = []
        if kind in ("rigid","both"): parts.append(reps_rigid[r][res][:,18:])
        if kind in ("feat59","both"): parts.append(zf[f"r{r}_feat59"][res])
        Xs.append(np.concatenate(parts,axis=1).astype(np.float32) if len(parts)>1 else parts[0])
        Ys.append(zl[f"r{r}_{mode}_y"])
    return (np.concatenate(Xs), np.concatenate(Ys)) if Xs else (np.zeros((0,0),np.float32), np.zeros((0,6),np.uint8))

def arch_with_extra(feature_set, kind):
    """{mode:{prot:(X,Y)}}: architecture features + extra columns appended."""
    split_prots = ALL_PROTS
    out = {}
    for mode in MODES:
        data = A.build(str(BASE/"data/labels"), split_prots, mode, feature_set)
        merged = {}
        for prot,(X,Y) in data.items():
            Xe, Ye = extra_rows(prot, mode, kind)
            assert len(Xe)==len(X) and (Ye==Y).all(), (prot, mode, len(Xe), len(X))
            merged[prot] = (np.concatenate([X, Xe],axis=1), Y)
        out[mode] = merged
        print(f"built {feature_set}+{kind} mode={mode}",flush=True)
    return out

def feat59_rigid_sep_data():
    """{mode:{prot:(X,Y)}} for R003: base18 + feat59 + rigid35."""
    out = {}
    for mode in MODES:
        merged = {}
        for prot in ALL_PROTS:
            zl = np.load(BASE/"data/labels"/f"{prot}.npz")
            _, reps_rigid = load2_cached(prot)
            zf = np.load(R.FEAT/f"{prot}.npz")
            Xs, Ys = [], []
            for r in (1,2,3):
                res = zl[f"r{r}_{mode}_res"]
                if not len(res): continue
                Xs.append(np.concatenate([zl[f"r{r}_res_X"][res], zf[f"r{r}_feat59"][res], reps_rigid[r][res][:,18:]],axis=1))
                Ys.append(zl[f"r{r}_{mode}_y"])
            if Xs: merged[prot] = (np.concatenate(Xs).astype(np.float32), np.concatenate(Ys))
        out[mode] = merged
        print(f"built feat59+rigid mode={mode}",flush=True)
    return out

def stack(data, prots):
    Xs=[data[p][0] for p in prots if p in data]; Ys=[data[p][1] for p in prots if p in data]
    return (np.concatenate(Xs), np.concatenate(Ys)) if Xs else (None,None)

def macro(per_mode, part):
    vals={"auprc":[],"auroc":[],"brier":[],"ece":[]}
    for mode in MODES:
        for hns in HORIZONS_NS:
            c=per_mode[mode][part][str(hns)]
            for k in vals:
                if c[k] is not None: vals[k].append(c[k])
    return {k:(float(np.mean(v)) if v else None) for k,v in vals.items()}

def run_sep(cache, sizes):
    out=[]
    for size in sizes:
        train_prots=sorted(ORDER[:size]); per_mode={}; t0=time.time(); mbytes=0; infer=0.0
        for mode in MODES:
            Xtr,Ytr=stack(cache[mode],train_prots); Xva,Yva=stack(cache[mode],VAL); Xte,Yte=stack(cache[mode],TEST)
            cells={"train_proteins":train_prots,"n_train":int(len(Xtr)),"val":{},"test":{}}
            for hi,hns in enumerate(HORIZONS_NS):
                ytr=Ytr[:,hi]; clf=HistGradientBoostingClassifier(**MODEL_PARAMS)
                if ytr.min()==ytr.max():
                    pred_va=np.full(len(Xva),float(ytr.mean())); pred_te=np.full(len(Xte),float(ytr.mean()))
                else:
                    clf.fit(Xtr,ytr); buf=io.BytesIO(); pickle.dump(clf,buf); mbytes+=len(buf.getvalue())
                    tt=time.time(); pred_te=clf.predict_proba(Xte)[:,1]; infer+=time.time()-tt
                    pred_va=clf.predict_proba(Xva)[:,1]
                cells["val"][str(hns)]=R.cell_metrics(Yva[:,hi],pred_va); cells["test"][str(hns)]=R.cell_metrics(Yte[:,hi],pred_te)
            per_mode[mode]=cells; print(f"sep size={size} mode={mode}",flush=True)
        out.append({"size":size,"train_proteins":train_prots,"train_seconds":time.time()-t0-infer,
                    "test_infer_seconds_all_models":infer,"model_size_bytes_total":int(mbytes),
                    "peak_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0,
                    "macro_val":macro(per_mode,"val"),"macro_test":macro(per_mode,"test"),"per_mode":per_mode})
        print(f"sep size={size} macro_test={out[-1]['macro_test']}",flush=True)
    return out

def run_ens_feat(caches, sizes):
    """caches: {label: {mode:{prot:(X,Y)}}} for the two feature sets."""
    out=[]
    for size in sizes:
        train_prots=sorted(ORDER[:size])
        per_mode={m:{"n_train":int(len(stack(caches[list(caches)[0]][m],train_prots)[0])),"val":{},"test":{}} for m in MODES}
        t0=time.time(); mbytes=0; models={}
        for label,cache in caches.items():
            Xs,ys=[],[]
            for mi,mode in enumerate(MODES):
                X,Y=stack(cache[mode],train_prots)
                for hi in range(6):
                    oh_m=np.zeros((len(X),7),np.float32); oh_m[:,mi]=1.0
                    lh=np.full((len(X),1),np.log1p(HORIZONS_NS[hi]),np.float32)
                    oh_h=np.zeros((len(X),6),np.float32); oh_h[:,hi]=1.0
                    Xs.append(np.concatenate([X,oh_m,lh,oh_h],axis=1)); ys.append(Y[:,hi])
            clf=HistGradientBoostingClassifier(**MODEL_PARAMS); clf.fit(np.concatenate(Xs),np.concatenate(ys))
            buf=io.BytesIO(); pickle.dump(clf,buf); mbytes+=len(buf.getvalue()); models[label]=clf
        for part,prots in (("val",VAL),("test",TEST)):
            preds={}
            for label,cache in caches.items():
                Xs=[]
                for mi,mode in enumerate(MODES):
                    X,Y=stack(cache[mode],prots)
                    for hi in range(6):
                        oh_m=np.zeros((len(X),7),np.float32); oh_m[:,mi]=1.0
                        lh=np.full((len(X),1),np.log1p(HORIZONS_NS[hi]),np.float32)
                        oh_h=np.zeros((len(X),6),np.float32); oh_h[:,hi]=1.0
                        Xs.append(np.concatenate([X,oh_m,lh,oh_h],axis=1))
                preds[label]=models[label].predict_proba(np.concatenate(Xs))[:,1]
            pa=np.mean(list(preds.values()),axis=0); off=0
            for mode in MODES:
                X,Y=stack(caches[list(caches)[0]][mode],prots)
                for hi in range(6):
                    seg=pa[off:off+len(X)]; off+=len(X)
                    per_mode[mode][part][str(HORIZONS_NS[hi])]=R.cell_metrics(Y[:,hi],seg)
        out.append({"size":size,"train_proteins":train_prots,"train_seconds":time.time()-t0,
                    "model_size_bytes_total":int(mbytes),
                    "peak_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0,
                    "macro_val":macro(per_mode,"val"),"macro_test":macro(per_mode,"test"),"per_mode":per_mode})
        print(f"ens size={size} macro_test={out[-1]['macro_test']}",flush=True)
    return out

SPLIT=json.loads((BASE/"split.json").read_text())
TRAIN,VAL,TEST=SPLIT["train"],SPLIT["val"],SPLIT["test"]
ALL_PROTS=TRAIN+VAL+TEST
ORDER=TRAIN[:]; random.Random(12345).shuffle(ORDER)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--sizes",default="5,10,15,20")
    args=ap.parse_args(); sizes=[int(s) for s in args.sizes.split(",")]
    if args.config=="R003":
        cache=feat59_rigid_sep_data(); results=run_sep(cache,sizes)
        desc="separate per mode x horizon; base18 + feat59(all) + rigid35"
    elif args.config=="R004":
        caches={"full+rigid":arch_with_extra("full","rigid"),"spatfull+rigid":arch_with_extra("spatfull","rigid")}
        results=run_ens_feat(caches,sizes); desc="A14-style ensemble of two pooled models (full+rigid35, spatfull+rigid35), probability average"
    elif args.config=="R005":
        caches={"full+feat59+rigid":arch_with_extra("full","both"),"spatfull+feat59+rigid":arch_with_extra("spatfull","both")}
        results=run_ens_feat(caches,sizes); desc="A14-style ensemble, architecture features + feat59 + rigid35"
    else: raise SystemExit("unknown config")
    payload={"experiment":args.config,"description":desc,"model_params":MODEL_PARAMS,
             "split":{"train":TRAIN,"val":VAL,"test":TEST},"learning_curve_order":ORDER,
             "horizons_ns":list(HORIZONS_NS),"modes":list(MODES),"sizes":results}
    Path(args.out).write_text(json.dumps(payload,indent=2,ensure_ascii=False)); print("wrote",args.out)

if __name__=="__main__": main()
