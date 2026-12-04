"""R019: 6-model ensemble average of the R010, R015 and R013 forms.
(full / spatfull) x (spatial rigid35 / spatial body25 / seq+spatial rigid35).
R018's 4-model average gave a small test gain; this adds the R013 form
(both segmentations) as a third, more diverse member. Same fixed
split/protocol as R010.
Output: results_r019.json (checked against the experiment name).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import exp_combo as C
import exp_r009 as S

_cache = {}
def load9_cached(prot):
    if prot not in _cache: _cache[prot] = S.load9(prot)
    return _cache[prot]

ORIG_LOAD2 = C.load2_cached  # sequence rigid loader (must be restored for the R013 pair)

def add_spatial_rigid35(cache):
    for mode in C.MODES:
        for prot, (X, Y) in cache[mode].items():
            Xe, Ye = C.extra_rows(prot, mode, "rigid")
            assert len(Xe) == len(X) and (Ye == Y).all()
            cache[mode][prot] = (np.concatenate([X, Xe], axis=1), Y)
    return cache

def main():
    sizes = [5, 10, 15, 20]
    out = Path(__file__).parent.parent / "results_r019.json"
    assert out.name == "results_r019.json"
    # Per-size checkpointing: after each training size the result file is
    # rewritten, so a VM restart loses at most the size in progress.
    # A restart resumes from the sizes already in the file.
    done = {}
    if out.exists():
        try:
            done = {s["size"]: s for s in json.loads(out.read_text())["sizes"]}
            print(f"resuming from checkpoint: sizes done = {sorted(done)}", flush=True)
        except Exception as e:
            print(f"checkpoint unreadable ({e}); starting over", flush=True)
            done = {}
    C.load2_cached = load9_cached  # extra_rows reads spatial rigid (cols 18:)
    caches = {
        "full+both": C.arch_with_extra("full", "both"),
        "spatfull+both": C.arch_with_extra("spatfull", "both"),
        "full+both25": C.arch_with_extra("full", "both25"),
        "spatfull+both25": C.arch_with_extra("spatfull", "both25"),
    }
    # R013 pair: arch + feat59 + SEQ rigid35 first, then append spatial rigid35
    C.load2_cached = ORIG_LOAD2
    pair_full = C.arch_with_extra("full", "both")
    pair_spat = C.arch_with_extra("spatfull", "both")
    C.load2_cached = load9_cached
    caches["full+seq+spatial"] = add_spatial_rigid35(pair_full)
    caches["spatfull+seq+spatial"] = add_spatial_rigid35(pair_spat)
    results = [done[s] for s in sorted(done)]
    for size in sizes:
        if size in done:
            continue
        results.extend(C.run_ens_feat(caches, [size]))
        results = sorted(results, key=lambda r: r["size"])
        payload = {"experiment": "R019_ens6_r010_r015_r013",
                   "description": "6-model ensemble average of the R010 form "
                                  "(spatial rigid35), the R015 form (spatial "
                                  "body25 only) and the R013 form (seq+spatial "
                                  "rigid35).",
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
