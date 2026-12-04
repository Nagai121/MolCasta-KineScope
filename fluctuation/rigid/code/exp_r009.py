"""R009: spatial rigid bodies (k-means on t=0 CA coordinates) instead of
sequence/secondary-structure segments, then the same R002 feature set
(base18 + body 25 + cross-body 10), separate models per mode x horizon.

Motivation: R002's sequence bodies did not help pocket_open, and a pocket
is defined by space, not by sequence. Bodies are spatial clusters
(k = max(2, n//8), deterministic KMeans, ~8 residues per body, the same
scale as R001's mean segment size). Columns 3/4/5 of the body features
are redefined spatially (radial rank in body, distance to the body's most
central member, distance to its most peripheral member); the other 22
body columns keep their R001 meaning. Cross-body features are computed
with the same definitions as R002 but against the spatial bodies.
All inputs are t=0 only.
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
sys.path.insert(0, str(Path(__file__).parent))
import exp_rigid as R
import exp_rigid2 as R2

SPATIAL_NAMES = ["body_size","body_log_size","body_frac","radial_rank_in_body",
 "dist_to_body_centre_res","dist_to_body_edge_res",
 "body_ss_frac","body_rsasa_mean","body_rsasa_std","res_rsasa_minus_body","body_pack_mean","body_pack_std",
 "body_bend_mean","body_rg","body_aniso","body_dist_centroid","res_dist_body_centroid","res_radial_frac",
 "body_int_contact","body_ext_contact","body_nbrcnt_mean","mobility_proxy","body_mobility_mean",
 "body_mobility_std","res_mobility_minus_body"]

def spatial_bodies(ca):
    n = len(ca)
    k = max(2, n // 8)
    km = KMeans(n_clusters=k, n_init=10, random_state=20261204).fit(ca)
    return km.labels_.astype(int)

def spatial_body_features(ca, ss0, rsasa, feat59, nbr_ptr, nbr_idx, body):
    n = len(ca)
    bend = feat59[:, 9]; pack = feat59[:, 0]; occl = feat59[:, 24]
    mobility = (-pack) + rsasa - occl
    bodies = sorted(set(body.tolist()))
    prot_cent = ca.mean(0)
    out = np.zeros((n, len(SPATIAL_NAMES)), np.float32)
    body_of = body
    for bi in bodies:
        idx = np.where(body_of == bi)[0]; sub = ca[idx]; cent = sub.mean(0)
        d = np.linalg.norm(sub - cent, axis=1)
        rg = float(np.sqrt((d ** 2).mean())) if len(idx) else 0.0
        if len(idx) >= 3:
            cov = np.cov((sub - cent).T); ev = np.linalg.eigvalsh(cov)
            aniso = float(ev[-1] / max(ev.sum(), 1e-9))
        else:
            aniso = 1.0 / 3.0
        internal = external = 0
        for i in idx:
            nb = nbr_idx[nbr_ptr[i]:nbr_ptr[i + 1]]
            internal += int(np.isin(nb, idx).sum()); external += int((~np.isin(nb, idx)).sum())
        denom = max(len(idx), 1)
        order = np.argsort(d)
        rank = np.empty(len(idx), float); rank[order] = np.arange(len(idx)) / max(len(idx) - 1, 1)
        d_centre_res = np.linalg.norm(sub - sub[int(np.argmin(d))], axis=1)
        d_edge_res = np.linalg.norm(sub - sub[int(np.argmax(d))], axis=1)
        vals = {0: float(len(idx)), 1: float(np.log1p(len(idx))), 2: float(len(idx) / n),
                6: float(ss0[idx].mean()), 7: float(rsasa[idx].mean()), 8: float(rsasa[idx].std()),
                10: float(pack[idx].mean()), 11: float(pack[idx].std()), 12: float(bend[idx].mean()),
                13: rg, 14: aniso, 15: float(np.linalg.norm(cent - prot_cent)),
                19: float(internal / denom), 20: float(external / denom),
                21: float((nbr_ptr[idx + 1] - nbr_ptr[idx]).mean()),
                23: float(mobility[idx].mean()), 24: float(mobility[idx].std())}
        for j, i in enumerate(idx):
            for k, v in vals.items(): out[i, k] = v
            out[i, 3] = rank[j]; out[i, 4] = d_centre_res[j]; out[i, 5] = d_edge_res[j]
            out[i, 9] = rsasa[i] - vals[7]; out[i, 16] = float(d[j]); out[i, 17] = float(d[j] / max(rg, 1e-6))
            out[i, 22] = float(mobility[i]); out[i, 24] = float(mobility[i] - vals[23])
    return out

def spatial_cross_features(ca, rsasa, feat59, ptr, idx, body):
    n = len(ca); pack = feat59[:, 0]; occl = feat59[:, 24]
    mobility = (-pack) + rsasa - occl
    bodies = sorted(set(body.tolist()))
    cents = []; mob_b = []; size_b = []
    for bi in bodies:
        m = body == bi
        cents.append(ca[m].mean(0)); mob_b.append(float(mobility[m].mean())); size_b.append(int(m.sum()))
    cents = np.array(cents); out = np.zeros((n, len(R2.CROSS_NAMES)), np.float32)
    for i in range(n):
        nb = idx[ptr[i]:ptr[i + 1]]; bb = body[nb] if len(nb) else np.array([], int)
        out[i, 9] = len(bodies)
        if len(nb) == 0: continue
        uniq, counts = np.unique(bb, return_counts=True)
        out[i, 0] = len(uniq); out[i, 1] = float((bb == body[i]).mean()); out[i, 8] = float((bb == body[i]).sum())
        bm = np.array([mob_b[b] for b in bb]); out[i, 2] = float(bm.mean()); out[i, 3] = float(bm.std())
        others = [b for b in uniq if b != body[i]]
        out[i, 4] = float(np.mean([size_b[b] for b in others])) if others else 0.0
        if others:
            d = [np.linalg.norm(cents[b] - ca[i]) for b in others]; k = int(np.argmin(d))
            out[i, 5] = float(d[k]); out[i, 6] = float(mob_b[others[k]])
            oc = [counts[j] for j, b in enumerate(uniq) if b != body[i]]; out[i, 7] = float(max(oc) / len(nb))
    return out

def load9(prot):
    zl = np.load(R.BASE / "data/labels" / f"{prot}.npz")
    zn = np.load(R.BASE / "data/neighbors" / f"{prot}.npz")
    zf = np.load(R.FEAT / f"{prot}.npz")
    reps = {}; sizes = []
    for r in (1, 2, 3):
        ca = zn[f"r{r}_ca_xyz"]
        body = spatial_bodies(ca); sizes.append(float(np.bincount(body).mean()))
        bf = spatial_body_features(ca, zl[f"r{r}_ss0"], zl[f"r{r}_rsasa0"], zf[f"r{r}_feat59"],
                                   zn[f"r{r}_nbr8_ptr"], zn[f"r{r}_nbr8_idx"], body)
        cf = spatial_cross_features(ca, zl[f"r{r}_rsasa0"], zf[f"r{r}_feat59"],
                                    zn[f"r{r}_nbr8_ptr"], zn[f"r{r}_nbr8_idx"], body)
        reps[r] = np.concatenate([zl[f"r{r}_res_X"], bf, cf], axis=1).astype(np.float32)
    load9.mean_body_size = float(np.mean(sizes))
    return zl, reps

if __name__ == "__main__":
    import json
    R.load_protein = load9
    R.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("results_r009.json")
    res = json.loads(out.read_text())
    res["experiment"] = "R009_spatial_bodies_sep"
    res["model"] = "HistGradientBoosting, base18 + spatial-body25 + spatial-cross10, one model per mode x horizon"
    res["rigid_feature_names"] = SPATIAL_NAMES
    res["cross_feature_names"] = R2.CROSS_NAMES
    res["segmentation"] = "k-means on t=0 CA coordinates, k=max(2,n//8), random_state=20261204"
    res["mean_body_size"] = load9.mean_body_size
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("rewrote", out)
