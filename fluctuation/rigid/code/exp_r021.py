"""R021: 8-model ensemble average = R019's 6 models + R020's 2 models.
R020 alone lost to R010 (0.273 vs 0.275) because pocket_open collapsed,
but it was the best ever on ss_form (0.360) and strong on sasa_bury and
pocket_close. Averaging its different segmentation in may add diversity
to the R019 ensemble. Same fixed split/protocol as R010.
Per-size checkpointing (see R019): each training size is saved to
results_r021.json as it finishes, and a restart resumes from it.
Output: results_r021.json (checked against the experiment name).
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.cluster import AgglomerativeClustering
sys.path.insert(0, str(Path(__file__).parent))
import exp_combo as C
import exp_r009 as S

def agglom_bodies(ca):
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=8.0,
        linkage="average").fit(ca).labels_
    return labels.astype(int)

ORIG_SPATIAL_BODIES = S.spatial_bodies  # k-means bodies

def _make_loader():
    cache = {}
    def load(prot):
        if prot not in cache: cache[prot] = S.load9(prot)
        return cache[prot]
    return load

load_kmeans = _make_loader()
load_agglom = _make_loader()

ORIG_LOAD2 = C.load2_cached  # sequence rigid loader

def add_spatial_rigid35(cache):
    for mode in C.MODES:
        for prot, (X, Y) in cache[mode].items():
            Xe, Ye = C.extra_rows(prot, mode, "rigid")
            assert len(Xe) == len(X) and (Ye == Y).all()
            cache[mode][prot] = (np.concatenate([X, Xe], axis=1), Y)
    return cache

def main():
    sizes = [5, 10, 15, 20]
    out = Path(__file__).parent.parent / "results_r021.json"
    assert out.name == "results_r021.json"
    done = {}
    if out.exists():
        try:
            done = {s["size"]: s for s in json.loads(out.read_text())["sizes"]}
            print(f"resuming from checkpoint: sizes done = {sorted(done)}", flush=True)
        except Exception as e:
            print(f"checkpoint unreadable ({e}); starting over", flush=True)
            done = {}
    # R019's 6 caches (k-means spatial bodies)
    S.spatial_bodies = ORIG_SPATIAL_BODIES
    C.load2_cached = load_kmeans
    caches = {
        "full+both": C.arch_with_extra("full", "both"),
        "spatfull+both": C.arch_with_extra("spatfull", "both"),
        "full+both25": C.arch_with_extra("full", "both25"),
        "spatfull+both25": C.arch_with_extra("spatfull", "both25"),
    }
    C.load2_cached = ORIG_LOAD2
    pair_full = C.arch_with_extra("full", "both")
    pair_spat = C.arch_with_extra("spatfull", "both")
    C.load2_cached = load_kmeans
    caches["full+seq+spatial"] = add_spatial_rigid35(pair_full)
    caches["spatfull+seq+spatial"] = add_spatial_rigid35(pair_spat)
    # R020's 2 caches (agglomerative spatial bodies)
    S.spatial_bodies = agglom_bodies
    C.load2_cached = load_agglom
    caches["full+agglom"] = C.arch_with_extra("full", "both")
    caches["spatfull+agglom"] = C.arch_with_extra("spatfull", "both")
    results = [done[s] for s in sorted(done)]
    for size in sizes:
        if size in done:
            continue
        results.extend(C.run_ens_feat(caches, [size]))
        results = sorted(results, key=lambda r: r["size"])
        payload = {"experiment": "R021_ens8_r019_plus_agglom",
                   "description": "8-model ensemble average: R019's 6 models "
                                  "(k-means spatial bodies) plus R020's 2 models "
                                  "(agglomerative spatial bodies).",
                   "model_params": C.MODEL_PARAMS,
                   "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
                   "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
                   "modes": list(C.MODES), "sizes": results,
                   "partial": len(results) < len(sizes)}
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"checkpointed size={size} -> {out}", flush=True)
    payload["partial"] = False
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
