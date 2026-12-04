"""Extract the 59 t=0 features for every ATLAS replica in the base split.

Reads the same MiniTopol workspaces as the base gen_labels.py
(atoms.parquet + A.zarr), takes frame 10 (origin) coordinates only,
and writes data/feat59/<protein>.npz with r{1,2,3}_feat59 arrays whose
rows align exactly with the base labels' residue rows.

Also cross-checks alignment against the base labels: our total rSASA
and binary secondary structure must match r*_rsasa0 / r*_ss0 in
data/labels/<protein>.npz.

Run with the MiniTopol venv python (needs pandas, zarr, minitopol):
  ~/workspace/mt-venv/bin/python extract_features_atlas.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
import minitopol  # noqa: F401  (zarr codec registration)
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F

BASE = Path("/home/hatch/workspace/fluctuation-research/work/base")
HERE = Path(__file__).resolve().parent
ORIGIN = 10
ROOTS = ["/home/hatch/workspace/kinescope/work/g05_atlas_workspace",
         "/home/hatch/workspace/kinescope/work/k75_atlas",
         "/home/hatch/workspace/kinescope/work/k15_atlas",
         "/home/hatch/workspace/kinescope/gam/atlas-workspace"]


def find_replicas(protein):
    for root in ROOTS:
        cand = Path(root) / protein / "trajectories"
        if cand.is_dir():
            subs = sorted(cand.glob("atlas-*-analysis-R*"))
            if len(subs) == 3:
                return subs
    return None


def replica_arrays(tdir):
    atoms = pd.read_parquet(Path(tdir) / "atoms.parquet")
    root = zarr.open(str(Path(tdir) / "A.zarr"), mode="r")
    pos_frame = np.asarray(root["positions"][ORIGIN], dtype=np.float64)
    box = np.asarray(root["box"][ORIGIN], dtype=np.float64)
    box_lengths = np.diag(box) if np.allclose(
        box, np.diag(np.diag(box)), atol=1e-4) else None

    res_ids = sorted(atoms["residue_index"].unique())
    rank = {r: i for i, r in enumerate(res_ids)}
    pos, elements, res_idx, names = [], [], [], []
    amaps = [dict() for _ in res_ids]
    resnames = [None] * len(res_ids)
    atoms = atoms.sort_values("point")
    for row in atoms.itertuples():
        el = str(row.element).upper()
        if el == "H":
            continue
        ri = rank[row.residue_index]
        rn = str(row.residue_name).upper()
        rn = F.ALIASES.get(rn, rn)
        if rn == "MSE":
            rn = "MET"
        resnames[ri] = rn
        aname = str(row.name)
        if aname in amaps[ri]:
            continue
        amaps[ri][aname] = len(pos)
        pos.append(pos_frame[int(row.point)])
        elements.append(el)
        res_idx.append(ri)
        names.append(aname)
    return (np.asarray(pos), elements, np.asarray(res_idx, dtype=np.int32),
            names, resnames, amaps, box_lengths)


def main():
    split = json.loads((BASE / "split.json").read_text())
    proteins = split["train"] + split["val"] + split["test"]
    out_dir = HERE / "data" / "feat59"
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {}
    for p in proteins:
        out_file = out_dir / f"{p}.npz"
        if out_file.exists():
            print(p, "cached", flush=True)
            continue
        subs = find_replicas(p)
        assert subs is not None, f"trajectories not found: {p}"
        labels = np.load(BASE / "data" / "labels" / f"{p}.npz")
        bundle = {"protein": p, "feature_names": np.array(F.FEATURE_NAMES)}
        prot_check = {}
        t0 = time.time()
        for rep_i, tdir in enumerate(subs, 1):
            pos, elements, res_idx, names, resnames, amaps, box_len = \
                replica_arrays(tdir)
            X = F.compute_features_arrays(pos, elements, res_idx, names,
                                          resnames, amaps, box_len)
            bundle[f"r{rep_i}_feat59"] = X
            # alignment cross-check against the base labels
            st = {"pos": pos, "amaps": amaps}
            _, _, struct, _ = F.dssp_energy_matrix(pos, amaps)
            my_rsasa = (X[:, F.FEATURE_NAMES.index("rsasa_bb")]
                        + X[:, F.FEATURE_NAMES.index("rsasa_sc")])
            lab_rsasa = labels[f"r{rep_i}_rsasa0"]
            lab_ss = labels[f"r{rep_i}_ss0"]
            prot_check[f"r{rep_i}"] = {
                "n_res_feat": int(X.shape[0]),
                "n_res_labels": int(len(lab_rsasa)),
                "rsasa_max_abs_diff": float(np.abs(my_rsasa - lab_rsasa).max())
                if len(my_rsasa) == len(lab_rsasa) else None,
                "ss_agreement": float((struct == lab_ss).mean())
                if len(struct) == len(lab_ss) else None,
            }
        np.savez_compressed(out_file, **bundle)
        checks[p] = prot_check
        print(p, prot_check, f"{time.time() - t0:.0f}s", flush=True)
    (HERE / "data" / "feat59_checks.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False))
    print("wrote checks")


if __name__ == "__main__":
    main()
