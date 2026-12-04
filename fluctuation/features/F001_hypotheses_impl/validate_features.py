"""Smoke + cross-validation for features.py.

1. Runs compute_features on a PDB and checks shape / finiteness /
   non-constant columns.
2. Cross-checks total rSASA and the binary secondary-structure call
   against the public Ramac implementation (probe_t4m2_19mode), which
   needs MDAnalysis + OpenMM; skipped with a note if unavailable.

Usage: python3 validate_features.py <pdb_path>
"""
import json
import sys
import time

import numpy as np

import features


def main():
    pdb = sys.argv[1]
    t0 = time.time()
    X, names, resnames = features.compute_features(pdb)
    elapsed = time.time() - t0
    out = {
        "pdb": pdb,
        "n_res": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "all_finite": bool(np.isfinite(X).all()),
        "constant_columns": [names[i] for i in range(X.shape[1])
                             if float(X[:, i].std()) == 0.0],
        "seconds_this_vm": round(elapsed, 3),
        "per_phenomenon_columns": {},
    }
    for phen in features.PHENOMENON_GROUPS:
        Xm, cols = features.phenomenon_matrix(X, names, phen)
        out["per_phenomenon_columns"][phen] = int(Xm.shape[1])
    try:
        sys.path.insert(0, "/home/hatch/workspace/fluctuation-research/"
                           "reference/molcasta/Models/Ramac")
        from structure_record import structure_record
        from probe_t4m2_19mode import build_t4m2_extra_static
        rec = structure_record(pdb)
        extra = build_t4m2_extra_static(pdb, rec)
        pub_rsasa = extra["res_X"][:, 0]
        mine_rsasa = (X[:, names.index("rsasa_bb")]
                      + X[:, names.index("rsasa_sc")])
        st = features.parse_pdb(pdb)
        _, _, struct, _ = features.dssp_energy_matrix(st["pos"], st["amaps"])
        out["cross_check_public"] = {
            "rsasa_max_abs_diff": float(np.abs(mine_rsasa - pub_rsasa).max()),
            "ss_agreement": float((struct.astype(float)
                                    == extra["res_X"][:, 4]).mean()),
        }
    except Exception as e:  # public code needs MDAnalysis/OpenMM
        out["cross_check_public"] = f"skipped: {type(e).__name__}: {e}"
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
