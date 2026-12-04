"""R002: R001 rigid features + coupling between different rigid bodies
in the spatial neighbourhood (8 A). Motivation: in R001 pocket_open fell
below base, so sequence/secondary-structure bodies alone do not capture
how a spatial neighbourhood moves. These features describe, per residue,
how its spatial neighbours are split across other bodies and how mobile
those other bodies are. t=0 only, same protocol as base/R001.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import exp_rigid as R

CROSS_NAMES = ["nbr_distinct_bodies","nbr_frac_same_body","nbr_body_mob_mean","nbr_body_mob_std",
 "nbr_other_size_mean","dist_nearest_other_centroid","nearest_other_mob","nbr_largest_other_frac",
 "nbr_same_body_count","body_count_protein"]

def segment(ca, ss0, bend):
    n=len(ca); cuts={0,n}; thr=np.percentile(bend,75) if n>4 else 1e9
    for i in range(1,n):
        if ss0[i]!=ss0[i-1]: cuts.add(i)
        elif bend[i]>=thr and bend[i]>=bend[i-1] and (i+1>=n or bend[i]>=bend[i+1]): cuts.add(i)
    b=sorted(cuts); segs=[[b[i],b[i+1]] for i in range(len(b)-1)]; merged=[]
    for s,e in segs:
        if e-s<=2 and merged: merged[-1][1]=e
        else: merged.append([s,e])
    if len(merged)>1 and merged[0][1]-merged[0][0]<=2: merged[1][0]=merged[0][0]; merged=merged[1:]
    body=np.zeros(n,int)
    for bi,(s,e) in enumerate(merged): body[s:e]=bi
    return body, merged

def cross_features(ca, ss0, rsasa, feat59, ptr, idx):
    n=len(ca); bend=feat59[:,9]; pack=feat59[:,0]; occl=feat59[:,24]
    mobility=(-pack)+rsasa-occl
    body, merged = segment(ca, ss0, bend)
    cents=[]; mob_b=[]; size_b=[]
    for s,e in merged:
        cents.append(ca[s:e].mean(0)); mob_b.append(float(mobility[s:e].mean())); size_b.append(e-s)
    cents=np.array(cents); out=np.zeros((n,len(CROSS_NAMES)),np.float32)
    for i in range(n):
        nb=idx[ptr[i]:ptr[i+1]]; bb=body[nb] if len(nb) else np.array([],int)
        out[i,9]=len(merged)
        if len(nb)==0: continue
        uniq,counts=np.unique(bb,return_counts=True)
        out[i,0]=len(uniq); out[i,1]=float((bb==body[i]).mean()); out[i,8]=float((bb==body[i]).sum())
        bm=np.array([mob_b[b] for b in bb]); out[i,2]=float(bm.mean()); out[i,3]=float(bm.std())
        others=[b for b in uniq if b!=body[i]]
        out[i,4]=float(np.mean([size_b[b] for b in others])) if others else 0.0
        if others:
            d=[np.linalg.norm(cents[b]-ca[i]) for b in others]; k=int(np.argmin(d))
            out[i,5]=float(d[k]); out[i,6]=float(mob_b[others[k]])
            oc=[counts[j] for j,b in enumerate(uniq) if b!=body[i]]; out[i,7]=float(max(oc)/len(nb))
    return out

_ORIG_LOAD = R.load_protein

def load2(prot):
    zl,reps=_ORIG_LOAD(prot)
    zn=np.load(R.BASE/"data/neighbors"/f"{prot}.npz"); zf=np.load(R.FEAT/f"{prot}.npz")
    reps2={}
    for r in (1,2,3):
        cf=cross_features(zn[f"r{r}_ca_xyz"], zl[f"r{r}_ss0"], zl[f"r{r}_rsasa0"], zf[f"r{r}_feat59"], zn[f"r{r}_nbr8_ptr"], zn[f"r{r}_nbr8_idx"])
        reps2[r]=np.concatenate([reps[r],cf],axis=1).astype(np.float32)
    return zl,reps2

if __name__=="__main__":
    # reuse R001 main loop by swapping loader and feature width via globals
    import exp_rigid
    exp_rigid.load_protein = load2
    # patch stack width fallback and names in results
    orig_main = exp_rigid.main
    import json
    # simplest: run main; results experiment name overwritten post-hoc by caller
    orig_main()
