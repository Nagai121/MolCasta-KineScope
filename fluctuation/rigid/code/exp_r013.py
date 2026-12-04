"""R013: R010 form plus BOTH rigid segmentations.
A14-style ensemble (full / spatfull) on architecture features + feat59
+ sequence rigid35 (R005) + spatial rigid35 (R010, k=n//8). Tests whether
the two segmentations complement each other instead of one replacing
the other. Same fixed split/protocol as R010.
Output: results_r013.json (checked against the experiment name).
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

def main():
    sizes = [5, 10, 15, 20]
    caches = {}
    for label, fs in (("full+feat59+seq+spatial", "full"),
                      ("spatfull+feat59+seq+spatial", "spatfull")):
        cache = C.arch_with_extra(fs, "both")  # arch + feat59 + seq rigid35
        C.load2_cached = load9_cached  # extra_rows now reads spatial rigid35
        for mode in C.MODES:
            for prot, (X, Y) in cache[mode].items():
                Xe, Ye = C.extra_rows(prot, mode, "rigid")
                assert len(Xe) == len(X) and (Ye == Y).all()
                cache[mode][prot] = (np.concatenate([X, Xe], axis=1), Y)
        caches[label] = cache
        print(f"built {label}", flush=True)
    results = C.run_ens_feat(caches, sizes)
    payload = {"experiment": "R013_a14_feat59_seq_spatial_rigid",
               "description": "R010 form plus both rigid segmentations: "
                              "sequence rigid35 and spatial rigid35 (k=n//8).",
               "model_params": C.MODEL_PARAMS,
               "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
               "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
               "modes": list(C.MODES), "sizes": results}
    out = Path(__file__).parent.parent / "results_r013.json"
    assert out.name == "results_r013.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
