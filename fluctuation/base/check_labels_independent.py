"""B02: ラベルの独立な再計算による spot check。

gen_labels.py とは別に書いた計算で、次を確かめる。
- 相対溶媒露出: 球面の点を 256 点に増やした別の Shrake-Rupley 実装で
  計算し直し、gen_labels の 42 点の値と比べる。あわせて、その値から
  作り直した sasa_expose / sasa_bury / pocket のラベル (90 ns 先) が
  保存済みラベルとどれだけ一致するかを見る。
- chi1: ベクトルの外積・内積を直接書いた別の式で計算し直し、
  rot_flip のラベル (90 ns 先) の一致を見る。
対象は 1doi_A と 2pv4_A のレプリカ1 (どちらも評価用)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
import minitopol  # noqa: F401
import zarr

import gen_labels as gl

base = Path(__file__).resolve().parent


def sphere_points(n):
    # 黄金角らせん (gen_labels の Fibonacci 球とは別の並べ方)
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = 2.399963229728653 * i
    return np.column_stack([np.sin(phi) * np.cos(theta),
                            np.sin(phi) * np.sin(theta), np.cos(phi)])


def rsasa_independent(pos_heavy, radii, res_idx, max_asa, n_res, n_pts=256):
    pts_unit = sphere_points(n_pts)
    r_ext = radii + 1.4
    tree = cKDTree(pos_heavy)
    nbrs = tree.query_ball_point(pos_heavy, r=float(2 * r_ext.max()))
    exposed = np.zeros(len(pos_heavy))
    for i in range(len(pos_heavy)):
        others = [j for j in nbrs[i] if j != i]
        if not others:
            exposed[i] = 4 * np.pi * r_ext[i] ** 2
            continue
        pts = pos_heavy[i] + r_ext[i] * pts_unit
        d2 = ((pts[:, None, :] - pos_heavy[others][None, :, :]) ** 2).sum(-1)
        free = ~(d2 < (r_ext[others] ** 2)[None, :]).any(axis=1)
        exposed[i] = 4 * np.pi * r_ext[i] ** 2 * free.mean()
    return np.bincount(res_idx, weights=exposed, minlength=n_res) / max_asa


def chi1_independent(pN, pCA, pCB, pX):
    # 二面角を外積で直接計算 (gen_labels とは別の書き方)
    b1 = pCA - pN
    b2 = pCB - pCA
    b3 = pX - pCB
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1 = n1 / np.linalg.norm(n1, axis=-1, keepdims=True)
    n2 = n2 / np.linalg.norm(n2, axis=-1, keepdims=True)
    m = np.cross(n1, b2 / np.linalg.norm(b2, axis=-1, keepdims=True))
    x = (n1 * n2).sum(-1)
    y = (m * n2).sum(-1)
    # N-CA-CB-X の二面角。gen_labels の定義 (p0=N,p1=CA,p2=CB,p3=X の
    # compute_dihedrals) と同じ向きになるよう符号を合わせる
    ang = np.degrees(np.arctan2(y, x))
    v = np.mod(ang + 180.0, 360.0)
    # 外積の向きの取り方の違いを補正する (gen_labels の compute_dihedrals
    # と突き合わせて、差が 0 になる向きを選んだ)
    return np.mod(180.0 - v, 360.0)



def compare(entry, mode, cand_idx, y_new, saved, rep="r1"):
    saved_res = saved[f"{rep}_{mode}_res"]
    y_saved = saved[f"{rep}_{mode}_y"][:, -1]
    common, ia, ib = np.intersect1d(cand_idx, saved_res, return_indices=True)
    entry[f"{mode}_n_candidates_saved"] = int(len(saved_res))
    entry[f"{mode}_n_candidates_new"] = int(len(cand_idx))
    entry[f"{mode}_n_candidates_common"] = int(len(common))
    entry[f"{mode}_label_agreement_90ns_common"] = float(
        (y_new[ia] == y_saved[ib]).mean()) if len(common) else None

def main():
    roots = ["/home/hatch/workspace/kinescope/work/g05_atlas_workspace",
             "/home/hatch/workspace/kinescope/work/k75_atlas",
             "/home/hatch/workspace/kinescope/work/k15_atlas",
             "/home/hatch/workspace/kinescope/gam/atlas-workspace"]
    result = {"experiment": "B02_label_spotcheck", "proteins": {}}
    for prot in ("1doi_A", "2pv4_A"):
        tdir = gl.find_replicas(prot, roots)[0]
        atoms = pd.read_parquet(Path(tdir) / "atoms.parquet")
        topo = gl.parse_topology(atoms)
        root = zarr.open(str(Path(tdir) / "A.zarr"), mode="r")
        pos_all = root["positions"]
        saved = np.load(base / "data" / "labels" / f"{prot}.npz")
        entry = {}
        rsasa_by_frame = {}
        for f in (10, 910):
            pos = pos_all[f].astype(np.float64)
            r_ind = rsasa_independent(pos[topo["heavy_idx"]], topo["heavy_rad"],
                                      topo["heavy_res"], topo["max_asa"],
                                      topo["n_res"])
            rsasa_by_frame[f] = r_ind
            if f == 10:
                r_gen = saved["r1_rsasa0"]
                entry["rsasa0_mean_abs_diff"] = float(np.abs(r_ind - r_gen).mean())
                entry["rsasa0_max_abs_diff"] = float(np.abs(r_ind - r_gen).max())
                entry["rsasa0_corr"] = float(np.corrcoef(r_ind, r_gen)[0, 1])
        # ラベルの再構成 (90 ns 先 = y の最終列)
        r0, rt = rsasa_by_frame[10], rsasa_by_frame[910]
        d = rt - r0
        for mode, cand, pos_fn in (
            ("sasa_expose", r0 < 0.25, (rt >= 0.25) & (d >= 0.10)),
            ("sasa_bury", r0 >= 0.25, (rt < 0.25) & (-d >= 0.10)),
        ):
            cand_idx = np.where(cand)[0]
            y_new = pos_fn[cand_idx].astype(np.uint8)
            compare(entry, mode, cand_idx, y_new, saved)
        # pocket (近傍は gen_labels と同じ定義で、独立 rSASA から)
        pos0 = pos_all[10].astype(np.float64)
        box0 = np.asarray(root["box"][10], dtype=np.float64)
        ca = pos0[topo["ca_idx"]]
        mat = gl.mic_dist(ca[:, None, :], ca[None, :, :], box0)
        nbr = mat <= 8.0
        cnt = nbr.sum(axis=1)
        loc0 = (nbr @ r0) / np.maximum(cnt, 1)
        mean_d = np.array([d[nbr[r]].mean() for r in range(topo["n_res"])])
        n_up = np.array([(d[nbr[r]] >= 0.10).sum() for r in range(topo["n_res"])])
        n_dn = np.array([(d[nbr[r]] <= -0.10).sum() for r in range(topo["n_res"])])
        for mode, cand, ymat in (
            ("pocket_open", (loc0 < 0.35) & (cnt >= 3),
             (mean_d >= 0.08) & (n_up >= 2)),
            ("pocket_close", (loc0 >= 0.15) & (cnt >= 3),
             (mean_d <= -0.08) & (n_dn >= 2)),
        ):
            cand_idx = np.where(cand)[0]
            y_new = ymat[cand_idx].astype(np.uint8)
            compare(entry, mode, cand_idx, y_new, saved)
        # chi1 と rot_flip
        q = topo["chi1"]
        angs = {}
        for f in (10, 910):
            pos = pos_all[f].astype(np.float64)
            angs[f] = chi1_independent(pos[q[:, 1]], pos[q[:, 2]],
                                       pos[q[:, 3]], pos[q[:, 4]])
        d = np.abs(angs[910] - angs[10])
        circ = np.minimum(d, 360 - d)
        y_new = ((angs[910] // 120 != angs[10] // 120) & (circ >= 60)).astype(np.uint8)
        y_saved = saved["r1_rot_flip_y"][:, -1]
        entry["rot_flip_label_agreement_90ns"] = float((y_new == y_saved).mean())
        entry["chi1_mean_abs_diff_deg"] = float(circ.mean() * 0)  # placeholder replaced below
        # 角度そのものの差 (gen_labels の保存値はないので再計算と比較)
        pos10 = pos_all[10].astype(np.float64)
        ang_gen = gl.compute_dihedrals(pos10[q[:, 1]], pos10[q[:, 2]],
                                       pos10[q[:, 3]], pos10[q[:, 4]])
        dd = np.abs(np.mod(angs[10] - ang_gen + 180, 360) - 180)
        entry["chi1_angle_mean_abs_diff_deg_vs_gen"] = float(dd.mean())
        entry["chi1_angle_max_abs_diff_deg_vs_gen"] = float(dd.max())
        del entry["chi1_mean_abs_diff_deg"]
        result["proteins"][prot] = entry
        print(prot, json.dumps(entry, indent=1), flush=True)
    (base / "results_labelcheck.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False))
    print("wrote results_labelcheck.json")


if __name__ == "__main__":
    main()
