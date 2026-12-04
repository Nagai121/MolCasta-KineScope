"""R014: per-phenomenon hybrid chosen by VALIDATION (not test).
For each training size and each phenomenon, take predictions from the
system whose validation per-mode AUPRC (mean over 6 horizons) is best
among R005, R010, R013, A14. Macro averages are recomputed from the
merged per-mode cells for both val and test. No retraining.
The validation macro is circular by construction (selection used val);
the test macro is the honest check of whether val-guided routing
generalises. Train time / model size are the sums of the deployed systems.
"""
import copy, json
from pathlib import Path

HOME = Path.home()
MODES = ("rot_flip","sasa_expose","sasa_bury","ss_form","ss_diss","pocket_open","pocket_close")
HORIZONS = (1,5,10,30,50,90)

def pm_mean(entry, mode, part):
    return sum(entry["per_mode"][mode][part][str(h)]["auprc"] for h in HORIZONS) / 6

def macro(per_mode, part):
    vals = {"auprc":[],"auroc":[],"brier":[],"ece":[]}
    for mode in MODES:
        for h in HORIZONS:
            c = per_mode[mode][part][str(h)]
            for k in vals:
                if c[k] is not None: vals[k].append(c[k])
    return {k: (float(sum(v)/len(v)) if v else None) for k, v in vals.items()}

def main():
    srcs = {}
    r5 = json.load(open(HOME/"workspace/fluctuation-research/work/rigid/results_r005.json"))
    srcs["R005"] = {s["size"]: s for s in r5["sizes"]}
    r10 = json.load(open(HOME/"workspace/fluctuation-research/work/rigid/results_r010.json"))
    srcs["R010"] = {s["size"]: s for s in r10["sizes"]}
    r13 = json.load(open(HOME/"workspace/fluctuation-research/work/rigid/results_r013.json"))
    srcs["R013"] = {s["size"]: s for s in r13["sizes"]}
    arch = json.load(open(HOME/"workspace/fluctuation-research/work/architecture/results_full.json"))
    srcs["A14"] = {s["size"]: s for s in arch["A14_ens_feat"]["sizes"]}
    sizes_out = []
    for size in (5,10,15,20):
        per_mode, picks = {}, {}
        for mode in MODES:
            best = max(srcs, key=lambda k: pm_mean(srcs[k][size], mode, "val"))
            picks[mode] = best
            per_mode[mode] = copy.deepcopy(srcs[best][size]["per_mode"][mode])
        used = set(picks.values())
        sizes_out.append({
            "size": size,
            "train_proteins": srcs["R005"][size]["train_proteins"],
            "picks": picks,
            "train_seconds": sum(srcs[k][size]["train_seconds"] for k in used),
            "model_size_bytes_total": sum(srcs[k][size]["model_size_bytes_total"] for k in used),
            "peak_rss_mb": max(srcs[k][size]["peak_rss_mb"] for k in used),
            "macro_val": macro(per_mode, "val"),
            "macro_test": macro(per_mode, "test"),
            "per_mode": per_mode,
        })
        print(f"size={size} picks={picks} macro_test={sizes_out[-1]['macro_test']}", flush=True)
    payload = {
        "experiment": "R014_val_guided_hybrid",
        "description": "Per-phenomenon hybrid chosen by validation per-mode AUPRC "
                       "among R005, R010, R013, A14. Validation macro is circular; "
                       "test macro is the honest check.",
        "sources": {"R005": "this team", "R010": "this team", "R013": "this team",
                    "A14": "model-structure team (A14_ens_feat)"},
        "split": r5["split"],
        "learning_curve_order": r5["learning_curve_order"],
        "horizons_ns": list(HORIZONS), "modes": list(MODES),
        "sizes": sizes_out,
    }
    out = HOME/"workspace/fluctuation-research/work/rigid/results_r014.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
