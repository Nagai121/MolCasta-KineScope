"""R018: 4-model ensemble average of the R010 and R015 forms.
(full / spatfull) x (spatial rigid35 / spatial body-internal 25).
R010 and R015 differ only in the cross-body 10; averaging the two
variants tests whether they complement each other. run_ens_feat averages
all four pooled models' probabilities. Same fixed split/protocol as R010.
Output: results_r018.json (checked against the experiment name).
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
    caches = {
        "full+both": C.arch_with_extra("full", "both"),
        "spatfull+both": C.arch_with_extra("spatfull", "both"),
        "full+both25": C.arch_with_extra("full", "both25"),
        "spatfull+both25": C.arch_with_extra("spatfull", "both25"),
    }
    results = C.run_ens_feat(caches, sizes)
    payload = {"experiment": "R018_ens4_r010_r015",
               "description": "4-model ensemble average of the R010 form "
                              "(spatial rigid35) and the R015 form "
                              "(spatial body-internal 25 only).",
               "model_params": C.MODEL_PARAMS,
               "split": {"train": C.TRAIN, "val": C.VAL, "test": C.TEST},
               "learning_curve_order": C.ORDER, "horizons_ns": list(C.HORIZONS_NS),
               "modes": list(C.MODES), "sizes": results}
    out = Path(__file__).parent.parent / "results_r018.json"
    assert out.name == "results_r018.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
