"""R015: ablation of R010 - spatial rigid bodies WITHOUT the cross-body 10.
A14-style ensemble (full / spatfull) on architecture features + feat59
+ spatial body-internal 25 only. Compares against R010 (with cross10)
to see which rigid quantities carry the gain.
Same fixed split/protocol as R010.
Output: results_r015.json (checked against the experiment name).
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

C.load2_cached = load9_cached  # extra_rows now reads spatial rigid (cols 18:)

def main():
    sizes = [5, 10, 15, 20]
    caches = {"full+feat59+spatial25": C.arch_with_extra("full", "both25"),
              "spatfull+feat59+spatial25": C.arch_with_extra("spatfull", "both25")}
    results = C.run_ens_feat(caches, sizes)
    payload = {"experiment": "R015_a14_feat59_spatial25_nocross",
               "description": "R010 ablation: spatial body-internal 25 only, "
                              "cross-body 10 removed.",
               "model_params": C.MODEL_PARAMS,
               "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
               "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
               "modes": list(C.MODES), "sizes": results}
    out = Path(__file__).parent.parent / "results_r015.json"
    assert out.name == "results_r015.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
