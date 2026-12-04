"""R020: agglomerative spatial bodies instead of k-means.
R010 form (A14-style ensemble + feat59 + spatial rigid35), but the
spatial bodies are built by average-linkage agglomerative clustering
on t=0 CA coordinates with distance_threshold=8.0 A instead of k-means
with fixed k. Body sizes adapt to local density instead of being forced
to ~8 residues. Same fixed split/protocol as R010.
Per-size checkpointing (see R019): each training size is saved to
results_r020.json as it finishes, and a restart resumes from it.
Output: results_r020.json (checked against the experiment name).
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

S.spatial_bodies = agglom_bodies  # load9 now uses agglomerative bodies

_cache = {}
def load9_cached(prot):
    if prot not in _cache: _cache[prot] = S.load9(prot)
    return _cache[prot]

C.load2_cached = load9_cached  # extra_rows now reads spatial rigid35 (cols 18:)

def main():
    sizes = [5, 10, 15, 20]
    out = Path(__file__).parent.parent / "results_r020.json"
    assert out.name == "results_r020.json"
    done = {}
    if out.exists():
        try:
            done = {s["size"]: s for s in json.loads(out.read_text())["sizes"]}
            print(f"resuming from checkpoint: sizes done = {sorted(done)}", flush=True)
        except Exception as e:
            print(f"checkpoint unreadable ({e}); starting over", flush=True)
            done = {}
    caches = {"full+feat59+agglom": C.arch_with_extra("full", "both"),
              "spatfull+feat59+agglom": C.arch_with_extra("spatfull", "both")}
    results = [done[s] for s in sorted(done)]
    for size in sizes:
        if size in done:
            continue
        results.extend(C.run_ens_feat(caches, [size]))
        results = sorted(results, key=lambda r: r["size"])
        payload = {"experiment": "R020_a14_feat59_agglom_rigid",
                   "description": "R010 form with agglomerative spatial bodies "
                                  "(average linkage, distance_threshold=8.0 A) "
                                  "instead of k-means bodies.",
                   "segmentation": "agglomerative average-linkage on t=0 CA coordinates, distance_threshold=8.0",
                   "mean_body_size": S.load9.mean_body_size,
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
