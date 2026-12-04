"""R017: R010 form with BOTH body-internal 25s, no cross-body 10.
A14-style ensemble (full / spatfull) on architecture features + feat59
+ sequence body-internal 25 + spatial body-internal 25. R013 showed
both full rigid35s do not help; R015/R016 showed the body-internal 25
carries R010's gain. This tests whether the sequence body-internal
quantities add anything on top of the spatial ones.
Same fixed split/protocol as R010.
Output: results_r017.json (checked against the experiment name).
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
    for label, fs in (("full+feat59+seq25+spatial25", "full"),
                      ("spatfull+feat59+seq25+spatial25", "spatfull")):
        cache = C.arch_with_extra(fs, "both25")  # arch + feat59 + seq body25
        C.load2_cached = load9_cached  # extra_rows now reads spatial rigid
        for mode in C.MODES:
            for prot, (X, Y) in cache[mode].items():
                Xe, Ye = C.extra_rows(prot, mode, "rigid25")
                assert len(Xe) == len(X) and (Ye == Y).all()
                cache[mode][prot] = (np.concatenate([X, Xe], axis=1), Y)
        caches[label] = cache
        print(f"built {label}", flush=True)
    results = C.run_ens_feat(caches, sizes)
    payload = {"experiment": "R017_a14_feat59_seq25_spatial25",
               "description": "R010 form with both body-internal 25s "
                              "(sequence and spatial), no cross-body 10.",
               "model_params": C.MODEL_PARAMS,
               "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
               "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
               "modes": list(C.MODES), "sizes": results}
    out = Path(__file__).parent.parent / "results_r017.json"
    assert out.name == "results_r017.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
