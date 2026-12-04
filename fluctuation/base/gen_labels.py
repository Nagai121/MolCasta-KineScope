"""教師ラベル生成: ATLAS 解析版軌道 (MiniTopol A.zarr + atoms.parquet) から、
phenomena.md 第2節の定義どおりに揺らぎ族7現象のラベルを作る。

- 時刻0 = origin_frame 10、予測時点 = 1,5,10,30,50,90 ns
  (ATLAS 解析版は 0.1 ns/frame なので frame 10 + [10,50,100,300,500,900])
- rSASA と二次構造の計算は公開リポジトリ Models/Ramac/probe_t4m2_19mode.py の
  compute_rsasa / compute_dssp_structured と同じ実装を使う。
- pocket の候補条件は phenomena.md の値を使う (mean rSASA0 < 0.35 / >= 0.15、
  近傍数 >= 3)。probe 側の静的特徴量の候補 (< 0.30) とは定義が違うので混ぜない。
- 近傍 N8(r) は Cα 間距離 (周期境界の最小イメージ) が 8.0 Å 以下で、
  残基 r 自身を含む集合とする。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
import minitopol  # noqa: F401  (zarr codec 登録のため)
import zarr

HORIZON_FRAMES = (10, 50, 100, 300, 500, 900)
ORIGIN = 10
MODES = ("rot_flip", "sasa_expose", "sasa_bury", "ss_form", "ss_diss",
         "pocket_open", "pocket_close")

MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "HID": 224.0,
    "HIE": 224.0, "HIP": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0,
    "MET": 224.0, "PHE": 240.0, "PRO": 159.0, "SER": 155.0, "THR": 172.0,
    "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
VDW_R = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR", "PRO"}
POLAR_RES = {"SER", "THR", "ASN", "GLN", "CYS", "HIS", "HID", "HIE", "HIP"}
AROM_RES = {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}
CHARGED_RES = {"ARG", "LYS", "ASP", "GLU"}
CHI1_FOURTH = {
    "ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG", "GLU": "CG",
    "HIS": "CG", "HID": "CG", "HIE": "CG", "HIP": "CG", "ILE": "CG1", "LEU": "CG",
    "LYS": "CG", "MET": "CG", "PHE": "CG", "PRO": "CG", "SER": "OG", "THR": "OG1",
    "TRP": "CG", "TYR": "CG", "VAL": "CG1",
}


def _fibonacci_sphere(n=42):
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta),
                            np.sin(phi) * np.sin(theta), np.cos(phi)])


SPHERE_PTS = _fibonacci_sphere(42)


def compute_rsasa(pos_heavy, radii, res_idx, max_asa, n_res, probe_r=1.4):
    """probe_t4m2_19mode.compute_rsasa と同じ実装。"""
    r_ext = radii + probe_r
    tree = cKDTree(pos_heavy)
    nbrs = tree.query_ball_point(pos_heavy, r=2.0 * float(r_ext.max()))
    area_atom = np.zeros(len(pos_heavy), dtype=np.float64)
    for i, nb in enumerate(nbrs):
        if len(nb) <= 1:
            area_atom[i] = 4.0 * np.pi * (r_ext[i] ** 2)
            continue
        nb_arr = np.array([j for j in nb if j != i], dtype=np.int32)
        pts = pos_heavy[i] + r_ext[i] * SPHERE_PTS
        diff = pts[:, None, :] - pos_heavy[nb_arr][None, :, :]
        occ = ((diff * diff).sum(axis=-1) < (r_ext[nb_arr] ** 2)[None, :]).any(axis=1)
        area_atom[i] = 4.0 * np.pi * (r_ext[i] ** 2) * (1.0 - occ.mean())
    return (np.bincount(res_idx, weights=area_atom, minlength=n_res)
            / np.maximum(max_asa, 1.0)).astype(np.float32)


def compute_dihedrals(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
    v = b0 - (b0 * b1_u).sum(axis=-1, keepdims=True) * b1_u
    w = b2 - (b2 * b1_u).sum(axis=-1, keepdims=True) * b1_u
    return np.mod(np.degrees(np.arctan2(
        (np.cross(b1_u, v) * w).sum(axis=-1), (v * w).sum(axis=-1))), 360.0)


def compute_dssp_structured(pos, n_idx, ca_idx, c_idx, o_idx, valid_bb):
    """probe_t4m2_19mode.compute_dssp_structured と同じ実装。"""
    L = len(n_idx)
    if L < 5:
        return np.zeros(L, dtype=np.int8)
    pN, pC, pO = pos[n_idx], pos[c_idx], pos[o_idx]
    co = pC[:-1] - pO[:-1]
    co_u = co / np.maximum(np.linalg.norm(co, axis=-1, keepdims=True), 1e-8)
    pH = np.zeros_like(pN)
    pH[1:] = pN[1:] + 1.01 * co_u
    r_ON = np.linalg.norm(pO[None, :, :] - pN[:, None, :], axis=-1)
    r_CH = np.linalg.norm(pC[None, :, :] - pH[:, None, :], axis=-1)
    r_OH = np.linalg.norm(pO[None, :, :] - pH[:, None, :], axis=-1)
    r_CN = np.linalg.norm(pC[None, :, :] - pN[:, None, :], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        E = 27.888 * (1.0 / np.maximum(r_ON, 0.5) + 1.0 / np.maximum(r_CH, 0.5)
                      - 1.0 / np.maximum(r_OH, 0.5) - 1.0 / np.maximum(r_CN, 0.5))
    hb = (E < -0.5) & (r_ON < 5.5)
    hb[0, :] = False
    hb &= valid_bb[:, None] & valid_bb[None, :]
    ii = np.arange(L)
    hb[np.abs(ii[:, None] - ii[None, :]) < 2] = False
    struct = np.zeros(L, dtype=np.int8)
    t4 = np.array([bool(hb[i + 4, i]) for i in range(L - 4)], dtype=bool)
    for i in range(L - 5):
        if t4[i] and t4[i + 1]:
            struct[i + 1:i + 5] = 1
    t3 = np.array([bool(hb[i + 3, i]) for i in range(L - 3)], dtype=bool)
    for i in range(L - 4):
        if t3[i] and t3[i + 1]:
            struct[i + 1:i + 4] = 1
    for i in range(1, L - 1):
        for j in range(i + 3, L - 1):
            if (hb[i, j] and hb[j, i]) or (hb[i + 1, j - 1] and hb[j + 1, i - 1]) \
                    or (hb[i, j - 1] and hb[j + 1, i]) or (hb[j, i - 1] and hb[i + 1, j]):
                struct[i] = 1
                struct[j] = 1
    return struct


def mic_dist(a, b, box_mat):
    v = a - b
    if box_mat is not None and np.linalg.norm(box_mat[0]) > 1.0:
        if np.allclose(box_mat, np.diag(np.diag(box_mat)), atol=1e-4):
            L = np.diag(box_mat)
            v = v - L * np.rint(v / L)
        else:
            inv = np.linalg.inv(box_mat)
            fr = v @ inv
            fr -= np.rint(fr)
            v = fr @ box_mat
    return np.linalg.norm(v, axis=-1)


def parse_topology(atoms):
    maps, resnames, elements = [], [], {}
    heavy_idx, heavy_rad, heavy_res = [], [], []
    for ri, (_, grp) in enumerate(atoms.groupby("residue_index", sort=True)):
        nm = {}
        rn = str(grp["residue_name"].iloc[0]).upper()
        if rn == "MSE":
            rn = "MET"
        for idx, aname, el in zip(grp["point"].to_numpy(),
                                  grp["name"].to_numpy(),
                                  grp["element"].to_numpy()):
            aname = str(aname)
            nm[aname] = int(idx)
            if str(el).upper() != "H":
                heavy_idx.append(int(idx))
                heavy_rad.append(VDW_R.get(str(el).upper(), 1.70))
                heavy_res.append(ri)
        maps.append(nm)
        resnames.append(rn)
    n_res = len(maps)
    ca_idx = np.array([m.get("CA", -1) for m in maps], dtype=np.int32)
    n_idx = np.array([m.get("N", -1) for m in maps], dtype=np.int32)
    c_idx = np.array([m.get("C", -1) for m in maps], dtype=np.int32)
    o_idx = np.array([m.get("O", -1) for m in maps], dtype=np.int32)
    valid_bb = np.array([all(k in m for k in ("N", "CA", "C", "O")) for m in maps])
    chi1 = []
    for ri, (m, rn) in enumerate(zip(maps, resnames)):
        if rn in CHI1_FOURTH and all(k in m for k in ("N", "CA", "CB", CHI1_FOURTH[rn])):
            chi1.append((ri, m["N"], m["CA"], m["CB"], m[CHI1_FOURTH[rn]]))
    return {
        "n_res": n_res, "resnames": resnames, "maps": maps,
        "ca_idx": ca_idx, "n_idx": n_idx, "c_idx": c_idx, "o_idx": o_idx,
        "valid_bb": valid_bb,
        "heavy_idx": np.array(heavy_idx, dtype=np.int32),
        "heavy_rad": np.array(heavy_rad, dtype=np.float64),
        "heavy_res": np.array(heavy_res, dtype=np.int32),
        "max_asa": np.array([MAX_ASA.get(r, 180.0) for r in resnames]),
        "chi1": np.array(chi1, dtype=np.int32).reshape(-1, 5),
    }


def process_replica(tdir):
    atoms = pd.read_parquet(Path(tdir) / "atoms.parquet")
    topo = parse_topology(atoms)
    root = zarr.open(str(Path(tdir) / "A.zarr"), mode="r")
    pos_all, box_all = root["positions"], root["box"]
    frames = [ORIGIN] + [ORIGIN + h for h in HORIZON_FRAMES]
    n_res = topo["n_res"]

    rsasa = np.zeros((len(frames), n_res), dtype=np.float32)
    ss = np.zeros((len(frames), n_res), dtype=np.int8)
    chi1 = np.full((len(frames), n_res), np.nan, dtype=np.float32)
    has_chi1 = np.zeros(n_res, dtype=bool)
    if len(topo["chi1"]):
        has_chi1[topo["chi1"][:, 0]] = True
    ca_pos0 = box0 = None
    for fi, f in enumerate(frames):
        pos = pos_all[f].astype(np.float64)
        rsasa[fi] = compute_rsasa(pos[topo["heavy_idx"]], topo["heavy_rad"],
                                  topo["heavy_res"], topo["max_asa"], n_res)
        ss[fi] = compute_dssp_structured(pos, topo["n_idx"], topo["ca_idx"],
                                         topo["c_idx"], topo["o_idx"],
                                         topo["valid_bb"])
        if len(topo["chi1"]):
            q = topo["chi1"]
            chi1[fi, q[:, 0]] = compute_dihedrals(
                pos[q[:, 1]], pos[q[:, 2]], pos[q[:, 3]], pos[q[:, 4]]).astype(np.float32)
        if fi == 0:
            ca_pos0, box0 = pos[topo["ca_idx"]], np.asarray(box_all[f], dtype=np.float64)

    # 静的特徴量 (probe build_t4m2_extra_static の res_X 18列と同じ並び)
    ca_mat = mic_dist(ca_pos0[:, None, :], ca_pos0[None, :, :], box0)
    adj8 = (ca_mat < 8.0).astype(np.float32)
    np.fill_diagonal(adj8, 0.0)
    deg8 = adj8.sum(axis=1)
    adj10 = (ca_mat < 10.0).astype(np.float32)
    np.fill_diagonal(adj10, 0.0)
    deg10 = adj10.sum(axis=1)
    nbr8_incl = ca_mat <= 8.0
    nbr_cnt = nbr8_incl.sum(axis=1)
    rsasa0, ss0 = rsasa[0], ss[0].astype(np.float32)
    loc_r0 = (nbr8_incl @ rsasa0) / np.maximum(nbr_cnt, 1)
    ss_nbr_frac = (nbr8_incl @ ss0) / np.maximum(nbr_cnt, 1)
    rel_pos = np.array([min(r, n_res - 1 - r) / max(n_res / 2.0, 1.0)
                        for r in range(n_res)], dtype=np.float32)
    chi1_0 = np.where(has_chi1, chi1[0], 0.0)
    phi0 = np.zeros(n_res, dtype=np.float32)
    if n_res >= 3:
        ii_p = np.where(topo["valid_bb"][:-1] & topo["valid_bb"][1:])[0] + 1
        if len(ii_p):
            pos0 = pos_all[ORIGIN].astype(np.float64)
            phi0[ii_p] = np.radians(compute_dihedrals(
                pos0[topo["c_idx"][ii_p - 1]], pos0[topo["n_idx"][ii_p]],
                pos0[topo["ca_idx"][ii_p]], pos0[topo["c_idx"][ii_p]])).astype(np.float32)
    rn = topo["resnames"]
    res_X = np.column_stack([
        rsasa0, loc_r0, deg8, deg10, ss0, ss_nbr_frac, rel_pos,
        np.array([float(r in HYDROPHOBIC_RES) for r in rn], np.float32),
        np.array([float(r in AROM_RES) for r in rn], np.float32),
        np.array([float(r in CHARGED_RES) for r in rn], np.float32),
        np.array([float(r in POLAR_RES) for r in rn], np.float32),
        np.array([float(r == "PRO") for r in rn], np.float32),
        np.array([float(r == "GLY") for r in rn], np.float32),
        np.sin(np.radians(chi1_0)), np.cos(np.radians(chi1_0)),
        has_chi1.astype(np.float32),
        np.sin(phi0), np.cos(phi0),
    ]).astype(np.float32)

    out = {"res_X": res_X, "rsasa0": rsasa0, "ss0": ss0,
           "loc_r0": loc_r0.astype(np.float32),
           "nbr_cnt": nbr_cnt.astype(np.int32)}
    H = len(HORIZON_FRAMES)
    d_rsasa = rsasa[1:] - rsasa0[None, :]            # (H, n_res)
    # rot_flip
    cand = np.where(has_chi1)[0]
    y = np.zeros((len(cand), H), dtype=np.uint8)
    if len(cand):
        d = np.abs(chi1[1:][:, cand] - chi1[0][cand][None, :])
        circ = np.minimum(d, 360.0 - d)
        bin0 = (chi1[0][cand] // 120).astype(int)
        bint = (chi1[1:][:, cand] // 120).astype(int)
        y = ((bint != bin0[None, :]) & (circ >= 60.0)).T.astype(np.uint8)
    out["rot_flip_res"], out["rot_flip_y"] = cand.astype(np.int32), y
    # sasa_expose / sasa_bury
    for mode, cand_mask, pos_fn in (
        ("sasa_expose", rsasa0 < 0.25,
         lambda t: (rsasa[t] >= 0.25) & (d_rsasa[t - 1] >= 0.10)),
        ("sasa_bury", rsasa0 >= 0.25,
         lambda t: (rsasa[t] < 0.25) & (-d_rsasa[t - 1] >= 0.10)),
    ):
        cand = np.where(cand_mask)[0]
        y = np.zeros((len(cand), H), dtype=np.uint8)
        for hi in range(H):
            y[:, hi] = pos_fn(hi + 1)[cand]
        out[f"{mode}_res"], out[f"{mode}_y"] = cand.astype(np.int32), y
    # ss_form / ss_diss
    for mode, cand_mask, target in (
        ("ss_form", (ss[0] == 0) & topo["valid_bb"], 1),
        ("ss_diss", (ss[0] == 1) & topo["valid_bb"], 0),
    ):
        cand = np.where(cand_mask)[0]
        y = (ss[1:][:, cand] == target).T.astype(np.uint8)
        out[f"{mode}_res"], out[f"{mode}_y"] = cand.astype(np.int32), y
    # pocket_open / pocket_close
    mean_d = np.zeros((H, n_res), dtype=np.float32)
    cnt_up = np.zeros((H, n_res), dtype=np.int32)
    cnt_dn = np.zeros((H, n_res), dtype=np.int32)
    for r in range(n_res):
        nb = nbr8_incl[r]
        mean_d[:, r] = d_rsasa[:, nb].mean(axis=1)
        cnt_up[:, r] = (d_rsasa[:, nb] >= 0.10).sum(axis=1)
        cnt_dn[:, r] = (d_rsasa[:, nb] <= -0.10).sum(axis=1)
    for mode, cand_mask, ymat in (
        ("pocket_open", (loc_r0 < 0.35) & (nbr_cnt >= 3),
         (mean_d >= 0.08) & (cnt_up >= 2)),
        ("pocket_close", (loc_r0 >= 0.15) & (nbr_cnt >= 3),
         (mean_d <= -0.08) & (cnt_dn >= 2)),
    ):
        cand = np.where(cand_mask)[0]
        out[f"{mode}_res"] = cand.astype(np.int32)
        out[f"{mode}_y"] = ymat[:, cand].T.astype(np.uint8)
    return out


def find_replicas(protein, roots):
    for root in roots:
        cand = Path(root) / protein / "trajectories"
        if cand.is_dir():
            subs = sorted(cand.glob("atlas-*-analysis-R*"))
            if len(subs) == 3:
                return subs
    return None


def main():
    base = Path(__file__).resolve().parent
    split = json.loads((base / "split.json").read_text())
    proteins = split["train"] + split["val"] + split["test"]
    roots = ["/home/hatch/workspace/kinescope/work/g05_atlas_workspace",
             "/home/hatch/workspace/kinescope/work/k75_atlas",
             "/home/hatch/workspace/kinescope/work/k15_atlas",
             "/home/hatch/workspace/kinescope/gam/atlas-workspace"]
    out_dir = base / "data" / "labels"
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
        counts = {m: int(sum(len(bundle[f"r{r}_{m}_y"]) for r in (1, 2, 3)))
                  for m in MODES}
        print(p, counts, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
