"""R001: rigid-body features on top of base 18 static features.

Rigid bodies = contiguous sequence segments: split where the t=0
secondary-structure flag changes or the CA bend angle is a local peak
above the protein's 75th percentile; segments of <=2 residues are merged
into the neighbouring segment. Per residue we add body-level quantities
broadcast to members plus the residue's position inside its body.
All inputs are t=0 only. Model/eval protocol copied from base evaluate.py.
"""
import argparse, io, json, pickle, random, resource, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

MODES = ("rot_flip","sasa_expose","sasa_bury","ss_form","ss_diss","pocket_open","pocket_close")
HORIZONS_NS = (1,5,10,30,50,90)
MODEL_PARAMS = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                    min_samples_leaf=20, early_stopping=False, random_state=20261204)
BASE = Path.home()/"workspace/fluctuation-research/work/base"
FEAT = Path.home()/"workspace/fluctuation-research/work/features/data/feat59"

def ece15(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float); edges=np.linspace(0,1,16)
    idx=np.clip(np.digitize(p,edges[1:-1]),0,14); tot=0.0
    for b in range(15):
        m=idx==b
        if m.any(): tot+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(tot)

def cell_metrics(y,p):
    y=np.asarray(y); out={"n":int(len(y)),"base_rate":float(y.mean()) if len(y) else None}
    if len(y)==0 or y.min()==y.max():
        out.update({"auprc":None,"auroc":None,"brier":None,"ece":None}); return out
    out["auprc"]=float(average_precision_score(y,p)); out["auroc"]=float(roc_auc_score(y,p))
    out["brier"]=float(brier_score_loss(y,p)); out["ece"]=ece15(y,p); return out

RIGID_NAMES = ["body_size","body_log_size","body_frac","pos_in_body","dist_to_body_start","dist_to_body_end",
 "body_ss_frac","body_rsasa_mean","body_rsasa_std","res_rsasa_minus_body","body_pack_mean","body_pack_std",
 "body_bend_mean","body_rg","body_aniso","body_dist_centroid","res_dist_body_centroid","res_radial_frac",
 "body_int_contact","body_ext_contact","body_nbrcnt_mean","mobility_proxy","body_mobility_mean",
 "body_mobility_std","res_mobility_minus_body"]

def rigid_features(ca, ss0, rsasa, feat59, nbr_ptr, nbr_idx):
    n=len(ca)
    bend=feat59[:,9]  # ca_bend_deg
    pack=feat59[:,0]   # coord_smooth8 (packing proxy)
    occl=feat59[:,24]  # ca_occlusion
    mobility = (-pack) + rsasa - occl  # rough t0 mobility proxy (standardised later by learner splits)
    # segmentation
    cuts={0,n}
    thr=np.percentile(bend,75) if n>4 else 1e9
    for i in range(1,n):
        if ss0[i]!=ss0[i-1]: cuts.add(i)
        elif bend[i]>=thr and bend[i]>=bend[i-1] and (i+1>=n or bend[i]>=bend[i+1]): cuts.add(i)
    bounds=sorted(cuts); segs=[[bounds[i],bounds[i+1]] for i in range(len(bounds)-1)]
    # merge tiny segments into previous (or next if first)
    merged=[]
    for s,e in segs:
        if e-s<=2 and merged: merged[-1][1]=e
        else: merged.append([s,e])
    if len(merged)>1 and merged[0][1]-merged[0][0]<=2: merged[1][0]=merged[0][0]; merged=merged[1:]
    body_id=np.zeros(n,int)
    for bi,(s,e) in enumerate(merged): body_id[s:e]=bi
    prot_cent=ca.mean(0)
    out=np.zeros((n,len(RIGID_NAMES)),np.float32)
    for bi,(s,e) in enumerate(merged):
        idx=np.arange(s,e); sub=ca[idx]; cent=sub.mean(0)
        d=np.linalg.norm(sub-cent,axis=1); rg=float(np.sqrt((d**2).mean())) if len(idx) else 0.0
        if len(idx)>=3:
            cov=np.cov((sub-cent).T); ev=np.linalg.eigvalsh(cov); aniso=float(ev[-1]/max(ev.sum(),1e-9))
        else: aniso=1.0/3.0
        # internal / external contacts from nbr8 CSR
        internal=external=0
        for i in idx:
            nb=nbr_idx[nbr_ptr[i]:nbr_ptr[i+1]]
            internal+=int(np.isin(nb,idx).sum()); external+=int((~np.isin(nb,idx)).sum())
        denom=max(len(idx),1)
        vals={
          0:float(len(idx)),1:float(np.log1p(len(idx))),2:float(len(idx)/n),
          6:float(ss0[idx].mean()),7:float(rsasa[idx].mean()),8:float(rsasa[idx].std()),
          10:float(pack[idx].mean()),11:float(pack[idx].std()),12:float(bend[idx].mean()),
          13:rg,14:aniso,15:float(np.linalg.norm(cent-prot_cent)),
          19:float(internal/denom),20:float(external/denom),21:float(feat59[idx,0].mean()*0+ (nbr_ptr[idx+1]-nbr_ptr[idx]).mean()),
          23:float(mobility[idx].mean()),24:float(mobility[idx].std())}
        for j,i in enumerate(idx):
            for k,v in vals.items(): out[i,k]=v
            out[i,3]=(i-s)/max(e-s-1,1); out[i,4]=i-s; out[i,5]=e-1-i
            out[i,9]=rsasa[i]-vals[7]; out[i,16]=float(d[j]); out[i,17]=float(d[j]/max(rg,1e-6))
            out[i,22]=float(mobility[i]); out[i,25-1]=float(mobility[i]-vals[23])
    return out

def load_protein(prot):
    zl=np.load(BASE/"data/labels"/f"{prot}.npz"); zn=np.load(BASE/"data/neighbors"/f"{prot}.npz"); zf=np.load(FEAT/f"{prot}.npz")
    reps={}
    for r in (1,2,3):
        X18=zl[f"r{r}_res_X"]; f59=zf[f"r{r}_feat59"]
        rig=rigid_features(zn[f"r{r}_ca_xyz"], zl[f"r{r}_ss0"], zl[f"r{r}_rsasa0"], f59, zn[f"r{r}_nbr8_ptr"], zn[f"r{r}_nbr8_idx"])
        reps[r]=np.concatenate([X18,rig],axis=1).astype(np.float32)
    return zl,reps

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="results_r001.json"); ap.add_argument("--sizes",default="5,10,15,20")
    args=ap.parse_args(); sizes=[int(s) for s in args.sizes.split(",")]
    split=json.loads((BASE/"split.json").read_text()); train_all,val,test=split["train"],split["val"],split["test"]
    order=train_all[:]; random.Random(12345).shuffle(order)
    cache={p:load_protein(p) for p in train_all+val+test}
    def stack(prots,mode):
        Xs,Ys=[],[]
        for p in prots:
            zl,reps=cache[p]
            for r in (1,2,3):
                res=zl[f"r{r}_{mode}_res"]
                if len(res): Xs.append(reps[r][res]); Ys.append(zl[f"r{r}_{mode}_y"])
        return (np.concatenate(Xs),np.concatenate(Ys)) if Xs else (np.zeros((0,43),np.float32),np.zeros((0,6),np.uint8))
    results={"experiment":"R001_rigid_sep","model":"HistGradientBoosting, base18 + rigid25, one model per mode x horizon",
             "model_params":MODEL_PARAMS,"rigid_feature_names":RIGID_NAMES,"split":{"train":train_all,"val":val,"test":test},
             "learning_curve_order":order,"horizons_ns":list(HORIZONS_NS),"modes":list(MODES),"sizes":{}}
    for size in sizes:
        train_prots=sorted(order[:size]); per_mode={}; t0=time.time(); model_bytes=0; infer=0.0
        for mode in MODES:
            Xtr,Ytr=stack(train_prots,mode); Xva,Yva=stack(val,mode); Xte,Yte=stack(test,mode)
            cells={"train_proteins":train_prots,"n_train":int(len(Xtr)),"val":{},"test":{}}
            for hi,hns in enumerate(HORIZONS_NS):
                ytr=Ytr[:,hi]; clf=HistGradientBoostingClassifier(**MODEL_PARAMS)
                if ytr.min()==ytr.max():
                    pred_va=np.full(len(Xva),float(ytr.mean())); pred_te=np.full(len(Xte),float(ytr.mean()))
                else:
                    clf.fit(Xtr,ytr); buf=io.BytesIO(); pickle.dump(clf,buf); model_bytes+=len(buf.getvalue())
                    tt=time.time(); pred_te=clf.predict_proba(Xte)[:,1] if len(Xte) else np.zeros(0); infer+=time.time()-tt
                    pred_va=clf.predict_proba(Xva)[:,1] if len(Xva) else np.zeros(0)
                cells["val"][str(hns)]=cell_metrics(Yva[:,hi],pred_va); cells["test"][str(hns)]=cell_metrics(Yte[:,hi],pred_te)
            per_mode[mode]=cells; print(f"size={size} mode={mode} done",flush=True)
        def macro(pm,part):
            vals={"auprc":[],"auroc":[],"brier":[],"ece":[]}
            for mode in MODES:
                for hns in HORIZONS_NS:
                    c=pm[mode][part][str(hns)]
                    for k in vals:
                        if c[k] is not None: vals[k].append(c[k])
            return {k:(float(np.mean(v)) if v else None) for k,v in vals.items()}
        results["sizes"][str(size)]={"train_proteins":train_prots,"train_seconds":time.time()-t0-infer,
            "test_infer_seconds_all_models":infer,"model_size_bytes_total":int(model_bytes),
            "peak_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0,
            "macro_val":macro(per_mode,"val"),"macro_test":macro(per_mode,"test"),"per_mode":per_mode}
        print(f"size={size} macro_test={results['sizes'][str(size)]['macro_test']}",flush=True)
    Path(args.out).write_text(json.dumps(results,indent=2,ensure_ascii=False)); print("wrote",args.out)

if __name__=="__main__": main()
