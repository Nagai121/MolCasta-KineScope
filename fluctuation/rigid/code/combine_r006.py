"""R006: per-phenomenon hybrid, built from already-measured experiments
under the same fixed split/protocol (no retraining needed: each
phenomenon's predictions come from one complete system, and the hybrid
deploys both systems, taking pocket predictions from A14 and all other
phenomena from R005).

Sources:
- A14 (model-structure team): pooled ensemble of two models on different
  feature sets, results_full.json["A14_ens_feat"].
- R005 (this team): A14-style ensemble + feat59 + rigid35.
Macro/val/test averages are recomputed from the merged per-mode cells.
Train time and model size are the sums of the two deployed systems.
"""
import copy, json
from pathlib import Path

HOME = Path.home()
MODES = ("rot_flip","sasa_expose","sasa_bury","ss_form","ss_diss","pocket_open","pocket_close")
HORIZONS = (1,5,10,30,50,90)

def macro(per_mode, part):
    vals = {"auprc":[],"auroc":[],"brier":[],"ece":[]}
    for mode in MODES:
        for h in HORIZONS:
            c = per_mode[mode][part][str(h)]
            for k in vals:
                if c[k] is not None: vals[k].append(c[k])
    return {k: (float(sum(v)/len(v)) if v else None) for k, v in vals.items()}

def main():
    r5 = json.load(open(HOME/"workspace/fluctuation-research/work/rigid/results_r005.json"))
    arch = json.load(open(HOME/"workspace/fluctuation-research/work/architecture/results_full.json"))
    a14 = {s["size"]: s for s in arch["A14_ens_feat"]["sizes"]}
    r5s = {s["size"]: s for s in r5["sizes"]}
    sizes_out = []
    for size in (5,10,15,20):
        a, b = a14[size], r5s[size]
        per_mode = {}
        for mode in MODES:
            src = a if mode.startswith("pocket") else b
            per_mode[mode] = copy.deepcopy(src["per_mode"][mode])
        sizes_out.append({
            "size": size,
            "train_proteins": b["train_proteins"],
            "train_seconds": a["train_seconds"] + b["train_seconds"],
            "model_size_bytes_total": a["model_size_bytes_total"] + b["model_size_bytes_total"],
            "peak_rss_mb": max(a["peak_rss_mb"], b["peak_rss_mb"]),
            "macro_val": macro(per_mode, "val"),
            "macro_test": macro(per_mode, "test"),
            "per_mode": per_mode,
        })
        print(f"size={size} macro_test={sizes_out[-1]['macro_test']}", flush=True)
    payload = {
        "experiment": "R006_pocket_a14_others_r005",
        "description": "Hybrid: pocket_open/pocket_close predictions from A14, "
                       "all other phenomena from R005. Both systems are the "
                       "already-measured ones under the same fixed split; "
                       "macro averages recomputed from merged per-mode cells.",
        "sources": {
            "pocket": "A14_ens_feat (model-structure team, results_full.json)",
            "others": "R005_a14_feat59_rigid (this team, results_r005.json)",
        },
        "split": r5["split"],
        "learning_curve_order": r5["learning_curve_order"],
        "horizons_ns": list(HORIZONS), "modes": list(MODES),
        "sizes": sizes_out,
    }
    out = HOME/"workspace/fluctuation-research/work/rigid/results_r006.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
