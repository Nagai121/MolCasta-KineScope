"""R010: R005 with spatial bodies instead of sequence bodies.
A14-style ensemble (full / spatfull, probability average) on
architecture features + feat59 + spatial rigid35 (R009's bodies).
Same fixed split/protocol as R005 (0.218/0.263/0.244/0.260).
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import exp_combo as C
import exp_r009 as S

_cache = {}
def load9_cached(prot):
    if prot not in _cache: _cache[prot] = S.load9(prot)
    return _cache[prot]

C.load2_cached = load9_cached  # extra_rows now reads spatial rigid35 (cols 18:)

def main():
    sizes = [5, 10, 15, 20]
    caches = {"full+feat59+spatial": C.arch_with_extra("full", "both"),
              "spatfull+feat59+spatial": C.arch_with_extra("spatfull", "both")}
    results = C.run_ens_feat(caches, sizes)
    payload = {"experiment": "R010_a14_feat59_spatial_rigid",
               "description": "R005 with spatial rigid bodies (R009 k-means bodies) "
                              "instead of sequence/secondary-structure bodies.",
               "model_params": C.MODEL_PARAMS,
               "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
               "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
               "modes": list(C.MODES), "sizes": results}
    out = Path(__file__).parent.parent / "results_r010.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
