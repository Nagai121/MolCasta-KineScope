"""各残基の Cα 座標と、空間で近い残基の対応表を作る。

- 時刻0 (origin_frame=10) の Cα 座標 (Å)。
- 対応表は Cα 間距離 (周期境界の最小イメージ) が 8.0 Å 以下と
  12.0 Å 以下の2種類で、その残基自身は含まない。
- 形式は CSR 形式: *_ptr が残基ごとの開始位置 (長さ n_res+1)、
  *_idx が相手の残基番号、*_dist がその距離 (Å)。
- 出力は data/neighbors/{protein}.npz、タンパク質ごとに
  r1/r2/r3 の3レプリカ分を入れる。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
import minitopol  # noqa: F401
import zarr

from gen_labels import find_replicas, mic_dist, parse_topology

ORIGIN = 10


def csr_from_mask(mat, mask):
    n = mat.shape[0]
    ptr = np.zeros(n + 1, dtype=np.int32)
    idxs, dists = [], []
    for i in range(n):
        js = np.where(mask[i])[0]
        idxs.append(js.astype(np.int32))
        dists.append(mat[i, js].astype(np.float32))
        ptr[i + 1] = ptr[i] + len(js)
    return ptr, np.concatenate(idxs), np.concatenate(dists)


def process_replica(tdir):
    atoms = pd.read_parquet(Path(tdir) / "atoms.parquet")
    topo = parse_topology(atoms)
    root = zarr.open(str(Path(tdir) / "A.zarr"), mode="r")
    pos = root["positions"][ORIGIN].astype(np.float64)
    box = np.asarray(root["box"][ORIGIN], dtype=np.float64)
    ca_pos = pos[topo["ca_idx"]]
    mat = mic_dist(ca_pos[:, None, :], ca_pos[None, :, :], box)
    np.fill_diagonal(mat, np.inf)
    out = {"ca_xyz": ca_pos.astype(np.float32),
           "n_res": np.int32(topo["n_res"])}
    for cut, name in ((8.0, "nbr8"), (12.0, "nbr12")):
        ptr, idx, dist = csr_from_mask(mat, mat <= cut)
        out[f"{name}_ptr"], out[f"{name}_idx"], out[f"{name}_dist"] = ptr, idx, dist
    return out


def main():
    base = Path(__file__).resolve().parent
    import json
    split = json.loads((base / "split.json").read_text())
    proteins = split["train"] + split["val"] + split["test"]
    roots = ["/home/hatch/workspace/kinescope/work/g05_atlas_workspace",
             "/home/hatch/workspace/kinescope/work/k75_atlas",
             "/home/hatch/workspace/kinescope/work/k15_atlas",
             "/home/hatch/workspace/kinescope/gam/atlas-workspace"]
    out_dir = base / "data" / "neighbors"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = sys.argv[1:] or proteins
    for p in targets:
        out_file = out_dir / f"{p}.npz"
        if out_file.exists():
            print(p, "cached", flush=True)
            continue
        subs = find_replicas(p, roots)
        assert subs is not None, f"trajectories not found: {p}"
        t0 = time.time()
        bundle = {"protein": p}
        for rep_i, tdir in enumerate(subs, 1):
            r = process_replica(tdir)
            for k, v in r.items():
                bundle[f"r{rep_i}_{k}"] = v
        np.savez_compressed(out_file, **bundle)
        deg = float(np.mean(np.diff(bundle["r1_nbr8_ptr"])))
        print(p, f"mean_nbr8={deg:.1f}", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
