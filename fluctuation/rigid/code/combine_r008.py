"""R008: hybrid variant of R006 - pocket_open from R007b, pocket_close
from A14, all other phenomena from R005. Like R006, this combines
already-measured experiments under the same fixed split/protocol
(no retraining); macro averages are recomputed from merged per-mode cells.
Train time and model size are the sums of the three deployed systems.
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
    r7b = json.load(open(HOME/"workspace/fluctuation-research/work/rigid/results_r007b.json"))
    a14 = {s["size"]: s for s in arch["A14_ens_feat"]["sizes"]}
    r5s = {s["size"]: s for s in r5["sizes"]}
    r7bs = {s["size"]: s for s in r7b["sizes"]}
    sizes_out = []
    for size in (5,10,15,20):
        per_mode = {}
        for mode in MODES:
            src = r7bs[size] if mode == "pocket_open" else (a14[size] if mode == "pocket_close" else r5s[size])
            per_mode[mode] = copy.deepcopy(src["per_mode"][mode])
        sizes_out.append({
            "size": size,
            "train_proteins": r5s[size]["train_proteins"],
            "train_seconds": a14[size]["train_seconds"] + r5s[size]["train_seconds"] + r7bs[size]["train_seconds"],
            "model_size_bytes_total": a14[size]["model_size_bytes_total"] + r5s[size]["model_size_bytes_total"] + r7bs[size]["model_size_bytes_total"],
            "peak_rss_mb": max(a14[size]["peak_rss_mb"], r5s[size]["peak_rss_mb"], r7bs[size]["peak_rss_mb"]),
            "macro_val": macro(per_mode, "val"),
            "macro_test": macro(per_mode, "test"),
            "per_mode": per_mode,
        })
        print(f"size={size} macro_test={sizes_out[-1]['macro_test']}", flush=True)
    payload = {
        "experiment": "R008_open_r007b_close_a14_others_r005",
        "description": "Hybrid: pocket_open from R007b, pocket_close from A14, "
                       "all other phenomena from R005. Already-measured systems "
                       "under the same fixed split; macro averages recomputed "
                       "from merged per-mode cells.",
        "sources": {
            "pocket_open": "R007b_pocket_only_arch_cross (this team)",
            "pocket_close": "A14_ens_feat (model-structure team)",
            "others": "R005_a14_feat59_rigid (this team)",
        },
        "split": r5["split"],
        "learning_curve_order": r5["learning_curve_order"],
        "horizons_ns": list(HORIZONS), "modes": list(MODES),
        "sizes": sizes_out,
    }
    out = HOME/"workspace/fluctuation-research/work/rigid/results_r008.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", out)

if __name__ == "__main__":
    main()
