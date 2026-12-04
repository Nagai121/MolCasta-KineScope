"""R011: R010 with larger spatial bodies (k = n//12, mean body ~12 residues
instead of ~8). Tests whether the spatial segmentation granularity
matters once the bodies are combined with feat59 and the A14 ensemble.
Same fixed split/protocol as R010.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import exp_combo as C
import exp_r009 as S

S.BODY_DIVISOR = 12
_cache = {}
def load9_cached(prot):
    if prot not in _cache: _cache[prot] = S.load9(prot)
    return _cache[prot]

C.load2_cached = load9_cached

def main():
    sizes = [5, 10, 15, 20]
    caches = {"full+feat59+spatial12": C.arch_with_extra("full", "both"),
              "spatfull+feat59+spatial12": C.arch_with_extra("spatfull", "both")}
    results = C.run_ens_feat(caches, sizes)
    payload = {"experiment": "R011_a14_feat59_spatial12_rigid",
               "description": "R010 with larger spatial bodies (k=n//12, mean body ~12 residues).",
               "model_params": C.MODEL_PARAMS,
               "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
               "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
               "modes": list(C.MODES), "sizes": results}
    out = Path(__file__).parent.parent / "results_r011.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
