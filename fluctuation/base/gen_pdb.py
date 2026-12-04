"""時刻0 (origin_frame=10) の構造を PDB 形式で書き出す。
出力は data/pdb/{protein}_R{1,2,3}.pdb (重原子のみ、atoms.parquet の並び)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
import minitopol  # noqa: F401
import zarr

from gen_labels import find_replicas

ORIGIN = 10


def write_pdb(tdir, out_path):
    atoms = pd.read_parquet(Path(tdir) / "atoms.parquet")
    root = zarr.open(str(Path(tdir) / "A.zarr"), mode="r")
    pos = root["positions"][ORIGIN]
    lines = []
    for i, row in atoms.iterrows():
        x, y, z = pos[int(row["point"])]
        name = str(row["name"])
        lines.append(
            f"ATOM  {int(row['point']) + 1:5d} {name:^4s} "
            f"{str(row['residue_name']):>3s} A{int(row['residue_id']):4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {str(row['element']):>2s}")
    lines.append("END")
    Path(out_path).write_text("\n".join(lines) + "\n")


def main():
    base = Path(__file__).resolve().parent
    split = json.loads((base / "split.json").read_text())
    proteins = split["train"] + split["val"] + split["test"]
    roots = ["/home/hatch/workspace/kinescope/work/g05_atlas_workspace",
             "/home/hatch/workspace/kinescope/work/k75_atlas",
             "/home/hatch/workspace/kinescope/work/k15_atlas",
             "/home/hatch/workspace/kinescope/gam/atlas-workspace"]
    out_dir = base / "data" / "pdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in proteins:
        subs = find_replicas(p, roots)
        assert subs is not None, p
        for rep_i, tdir in enumerate(subs, 1):
            out = out_dir / f"{p}_R{rep_i}.pdb"
            if not out.exists():
                write_pdb(tdir, out)
        print(p, "done", flush=True)


if __name__ == "__main__":
    main()
