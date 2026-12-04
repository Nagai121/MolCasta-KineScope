"""Per-residue physical features for the 7 fluctuation phenomena.

Computes, from the t=0 structure only (a single PDB file), per-residue
features that go beyond the 18 static features already present in the
public Ramac code (res_X in probe_t4m2_19mode.build_t4m2_extra_static).

Dependencies: numpy + scipy only (no MDAnalysis), so it runs unchanged
on this VM and on Google Colab.

Definitions reused exactly from the public code:
- rSASA: Shrake-Rupley, 42-point Fibonacci sphere, probe 1.4 A,
  vdW radii C 1.70 / N 1.55 / O 1.52 / S 1.80 A, Tien et al. 2013 max ASA.
- Secondary structure: Kabsch-Sander backbone H-bond energy
  (structured = helix/sheet patterns of compute_dssp_structured).
- chi1: N-CA-CB-X with the same fourth-atom table as the public code.

No future information is used anywhere: every quantity is a function of
the input PDB coordinates alone.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- tables
VDW_R = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
CHI1_FOURTH = {
    "ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG",
    "GLU": "CG", "HIS": "CG", "ILE": "CG1", "LEU": "CG", "LYS": "CG",
    "MET": "CG", "PHE": "CG", "PRO": "CG", "SER": "OG", "THR": "OG1",
    "TRP": "CG", "TYR": "CG", "VAL": "CG1",
}
CHI2_FOURTH = {  # (atom before, fourth) for chi2 = CA-CB-CG-X
    "ARG": "CD", "ASN": "OD1", "ASP": "OD1", "GLN": "CD", "GLU": "CD",
    "HIS": "ND1", "ILE": "CD1", "LEU": "CD1", "LYS": "CD", "MET": "SD",
    "PHE": "CD1", "TRP": "CD1", "TYR": "CD1",
}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
# Known per-amino-acid constants (textbook values, not data-derived):
KD_HYDRO = {  # Kyte-Doolittle
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5, "MET": 1.9,
    "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8, "TRP": -0.9,
    "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "ASP": -3.5, "GLU": -3.5,
    "ASN": -3.5, "GLN": -3.5, "LYS": -3.9, "ARG": -4.5,
}
RES_VOLUME = {  # A^3, Zamyatnin
    "GLY": 60.1, "ALA": 88.6, "SER": 89.0, "CYS": 108.5, "ASP": 111.1,
    "PRO": 112.7, "ASN": 114.1, "THR": 116.1, "GLU": 138.4, "VAL": 140.0,
    "GLN": 143.8, "HIS": 153.2, "MET": 162.9, "ILE": 166.7, "LEU": 166.7,
    "LYS": 168.6, "TYR": 193.6, "PHE": 189.9, "ARG": 173.4, "TRP": 227.8,
}
N_ROTATABLE = {  # sidechain rotatable bonds, common textbook counts
    "ALA": 0, "GLY": 0, "SER": 1, "CYS": 1, "THR": 1, "VAL": 1, "PRO": 1,
    "ASN": 2, "ASP": 2, "ILE": 2, "LEU": 2, "PHE": 2, "TYR": 2, "TRP": 2,
    "HIS": 2, "GLN": 3, "GLU": 3, "MET": 3, "LYS": 4, "ARG": 4,
}
ALIASES = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS",
           "HSE": "HIS", "HSP": "HIS", "CYX": "CYS", "MSE": "MET"}


def _fibonacci_sphere(n: int = 42) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta),
                            np.sin(phi) * np.sin(theta), np.cos(phi)])


SPHERE_PTS = _fibonacci_sphere(42)


# ---------------------------------------------------------------- parsing
def parse_pdb(path):
    """Parse heavy atoms from a PDB file. Returns dict with per-atom arrays
    and per-residue atom-name maps. Residues without a full backbone
    (N, CA, C, O) are dropped, matching the public parse_topology."""
    atoms = []  # (res_key, resname, atom_name, xyz, element)
    order = []
    seen = set()
    with open(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            aname = line[12:16].strip()
            if aname.startswith("H") or (len(aname) > 1 and aname[0].isdigit()
                                          and aname[1] == "H"):
                continue
            resname = ALIASES.get(line[17:20].strip(), line[17:20].strip())
            chain = line[21]
            resseq = line[22:26].strip()
            icode = line[26].strip()
            key = (chain, resseq, icode)
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]),
                                float(line[46:54])])
            except ValueError:
                continue
            elem = line[76:78].strip().upper()[:1] or aname[0].upper()
            if key not in seen:
                seen.add(key)
                order.append(key)
            atoms.append((key, resname, aname, xyz, elem))
    by_res = {k: {} for k in order}
    resname_of = {}
    heavy = []  # (res_index, atom_name, xyz, element)
    for key, resname, aname, xyz, elem in atoms:
        resname_of[key] = resname
    idx_of = {k: i for i, k in enumerate(order)}
    for key, resname, aname, xyz, elem in atoms:
        ri = idx_of[key]
        if aname in by_res[key]:
            continue  # first altloc only
        by_res[key][aname] = len(heavy)
        heavy.append((ri, aname, xyz, elem))
    keep = [i for i, k in enumerate(order)
            if {"N", "CA", "C", "O"}.issubset(by_res[k])]
    remap = {old: new for new, old in enumerate(keep)}
    pos, res_idx, names, elems, is_bb = [], [], [], [], []
    amaps = []
    for old in keep:
        k = order[old]
        amap = {}
        for aname, hi in by_res[k].items():
            _, _, xyz, elem = heavy[hi]
            amap[aname] = len(pos)
            pos.append(xyz)
            res_idx.append(remap[old])
            names.append(aname)
            elems.append(elem)
            is_bb.append(aname in BACKBONE)
        amaps.append(amap)
    return {
        "pos": np.asarray(pos, dtype=np.float64),
        "res_idx": np.asarray(res_idx, dtype=np.int32),
        "atom_names": names,
        "elements": elems,
        "is_bb": np.asarray(is_bb, dtype=bool),
        "resnames": [resname_of[order[o]] for o in keep],
        "amaps": amaps,
        "n_res": len(keep),
    }


# ---------------------------------------------------------------- helpers
def dihedrals(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
    v = b0 - (b0 * b1_u).sum(axis=-1, keepdims=True) * b1_u
    w = b2 - (b2 * b1_u).sum(axis=-1, keepdims=True) * b1_u
    return np.mod(np.degrees(np.arctan2(
        (np.cross(b1_u, v) * w).sum(axis=-1), (v * w).sum(axis=-1))), 360.0)


def per_atom_asa(pos, radii, probe_r=1.4):
    """Shrake-Rupley per-atom ASA (A^2), same scheme as the public code."""
    r_ext = radii + probe_r
    tree = cKDTree(pos)
    nbrs = tree.query_ball_point(pos, r=2.0 * float(r_ext.max()))
    area = np.zeros(len(pos))
    for i, nb in enumerate(nbrs):
        others = [j for j in nb if j != i]
        if not others:
            area[i] = 4.0 * np.pi * r_ext[i] ** 2
            continue
        nb_arr = np.asarray(others)
        pts = pos[i] + r_ext[i] * SPHERE_PTS
        diff = pts[:, None, :] - pos[nb_arr][None, :, :]
        occ = ((diff * diff).sum(-1) < (r_ext[nb_arr] ** 2)[None, :]).any(1)
        area[i] = 4.0 * np.pi * r_ext[i] ** 2 * (1.0 - occ.mean())
    return area


def dssp_energy_matrix(pos, amaps):
    """Kabsch-Sander H-bond energy matrix E[i, j] (i = acceptor residue
    index via its C/O, j = donor via its N/H), same formula as public code.
    Returns (E, structured) with structured from the public pattern rules."""
    n = len(amaps)
    n_idx = np.array([a["N"] for a in amaps])
    ca_idx = np.array([a["CA"] for a in amaps])
    c_idx = np.array([a["C"] for a in amaps])
    o_idx = np.array([a["O"] for a in amaps])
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
    ii = np.arange(n)
    hb[np.abs(ii[:, None] - ii[None, :]) < 2] = False
    struct = np.zeros(n, dtype=np.int8)
    if n >= 6:
        t4 = np.array([bool(hb[i + 4, i]) for i in range(n - 4)])
        for i in range(n - 5):
            if t4[i] and t4[i + 1]:
                struct[i + 1:i + 5] = 1
        t3 = np.array([bool(hb[i + 3, i]) for i in range(n - 3)])
        for i in range(n - 4):
            if t3[i] and t3[i + 1]:
                struct[i + 1:i + 4] = 1
        for i in range(1, n - 1):
            for j in range(i + 3, n - 1):
                if ((hb[i, j] and hb[j, i])
                        or (hb[i + 1, j - 1] and hb[j + 1, i - 1])
                        or (hb[i, j - 1] and hb[j + 1, i])
                        or (hb[j, i - 1] and hb[i + 1, j])):
                    struct[i] = 1
                    struct[j] = 1
    return E, hb, struct, r_ON


def _run_stats(binary):
    """For a 0/1 sequence: length of the run containing each position and
    distance to the nearest run edge (in residues)."""
    n = len(binary)
    run_len = np.ones(n)
    edge = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and binary[j + 1] == binary[i]:
            j += 1
        run_len[i:j + 1] = j - i + 1
        for k in range(i, j + 1):
            edge[k] = min(k - i, j - k)
        i = j + 1
    return run_len, edge


# ---------------------------------------------------------------- main
FEATURE_NAMES = [
    # common packing / void / local geometry
    "coord_smooth8", "nearest_inter", "nearest3_inter_mean",
    "sc_pack6", "sc_pack10", "tip_pack6", "tip_contacts45",
    "nbr_aniso", "nbr_centroid_off", "ca_bend_deg",
    "ca_dist_i2", "ca_dist_i3", "ca_dist_i4", "seq_term_dist",
    # sasa decomposition / neighbourhood distribution
    "rsasa_bb", "rsasa_sc", "sc_sasa_frac", "nbr_rsasa_std",
    "nbr_rsasa_min", "nbr_rsasa_max", "rsasa_minus_nbrmean",
    "nbr_frac_mid_rsasa", "nbr_frac_buried", "nbr_frac_exposed",
    "ca_occlusion", "nbr_rsasa_wmean", "nbr_pack_std",
    "nbr_near_contact_mean",
    # rotamer
    "chi1_to_boundary", "chi1_to_center", "chi2_sin", "chi2_cos",
    "has_chi2", "sc_length", "n_sc_heavy", "sc_clash_margin",
    "n_rotatable", "kd_hydro", "res_volume",
    # secondary structure (continuous)
    "hb_e_best", "hb_e_donor", "hb_e_acceptor", "hb_e_sum", "hb_n_bonds",
    "hb_partner_on_dist", "run_len_state", "run_edge_dist",
    "psi_sin", "psi_cos", "rama_dist_helix", "rama_dist_sheet",
    "seqwin_ss_m2", "seqwin_ss_m4", "helix_on_dist_i4", "ca_dist_i4_helix_ref",
    # pocket (neighbourhood collective)
    "nbr_mid_count", "nbr_buried_deficit", "nbr_exposed_excess",
    "loc_occlusion_mean",
]

# Which feature groups are hypothesised to matter per phenomenon.
PHENOMENON_GROUPS = {
    "rot_flip": ["common", "rotamer"],
    "sasa_expose": ["common", "sasa"],
    "sasa_bury": ["common", "sasa", "identity"],
    "ss_form": ["common", "ss"],
    "ss_diss": ["common", "ss", "sasa"],
    "pocket_open": ["common", "sasa", "pocket"],
    "pocket_close": ["common", "sasa", "pocket"],
}
GROUP_FEATURES = {
    "common": FEATURE_NAMES[0:14],
    "sasa": FEATURE_NAMES[14:28],
    "rotamer": FEATURE_NAMES[28:36],
    "identity": ["n_rotatable", "kd_hydro", "res_volume"],
    "ss": FEATURE_NAMES[39:55],
    "pocket": FEATURE_NAMES[55:59],
}


def compute_features(pdb_path):
    """Returns (X, feature_names, resnames): X is (n_res, n_features)
    float32, computed from the t=0 structure only."""
    st = parse_pdb(pdb_path)
    pos, res_idx, n_res = st["pos"], st["res_idx"], st["n_res"]
    resnames, amaps = st["resnames"], st["amaps"]
    radii = np.array([VDW_R.get(e, 1.70) for e in st["elements"]])
    ca_pos = pos[[a["CA"] for a in amaps]]
    F = {name: np.zeros(n_res, dtype=np.float64) for name in FEATURE_NAMES}

    # ---- SASA (per atom -> per residue, split backbone / sidechain)
    asa = per_atom_asa(pos, radii)
    max_asa = np.array([MAX_ASA.get(r, 180.0) for r in resnames])
    tot = np.bincount(res_idx, weights=asa, minlength=n_res)
    bb = np.bincount(res_idx, weights=asa * st["is_bb"], minlength=n_res)
    sc = tot - bb
    rsasa = tot / np.maximum(max_asa, 1.0)
    F["rsasa_bb"] = bb / np.maximum(max_asa, 1.0)
    F["rsasa_sc"] = sc / np.maximum(max_asa, 1.0)
    F["sc_sasa_frac"] = sc / np.maximum(tot, 1e-6)

    # ---- CA neighbourhood (8 A, incl. self for local means)
    ca_tree = cKDTree(ca_pos)
    nbr8 = ca_tree.query_ball_point(ca_pos, r=8.0)
    nbr8_other = [[j for j in nb if j != i] for i, nb in enumerate(nbr8)]
    deg8 = np.array([len(x) for x in nbr8_other], dtype=np.float64)
    for i in range(n_res):
        nb = nbr8[i]
        vals = rsasa[nb]
        F["nbr_rsasa_std"][i] = vals.std()
        F["nbr_rsasa_min"][i] = vals.min()
        F["nbr_rsasa_max"][i] = vals.max()
        F["rsasa_minus_nbrmean"][i] = rsasa[i] - vals.mean()
        F["nbr_frac_mid_rsasa"][i] = np.mean((vals >= 0.15) & (vals <= 0.35))
        F["nbr_frac_buried"][i] = np.mean(vals < 0.25)
        F["nbr_frac_exposed"][i] = np.mean(vals >= 0.25)
        d = np.linalg.norm(ca_pos[nb] - ca_pos[i], axis=1)
        w = 1.0 / np.maximum(d, 1.0)
        F["nbr_rsasa_wmean"][i] = np.sum(w * vals) / np.sum(w)
        F["nbr_mid_count"][i] = float(np.sum((vals >= 0.15) & (vals <= 0.35)))
        F["nbr_buried_deficit"][i] = np.sum(np.maximum(0.25 - vals, 0.0))
        F["nbr_exposed_excess"][i] = np.sum(np.maximum(vals - 0.25, 0.0))
    F["nbr_pack_std"] = np.array([
        deg8[nbr8_other[i]].std() if nbr8_other[i] else 0.0
        for i in range(n_res)])

    # ---- heavy-atom packing
    heavy_tree = cKDTree(pos)
    own = [np.where(res_idx == i)[0] for i in range(n_res)]
    ca_idx_arr = np.array([a["CA"] for a in amaps])
    # continuous coordination of CA against other residues' heavy atoms
    ball10 = heavy_tree.query_ball_point(ca_pos, r=10.0)
    for i in range(n_res):
        js = np.array([j for j in ball10[i] if res_idx[j] != i],
                      dtype=np.int64)
        if len(js):
            d = np.linalg.norm(pos[js] - ca_pos[i], axis=1)
            F["coord_smooth8"][i] = np.exp(-(d / 8.0) ** 2).sum()
    # nearest inter-residue heavy distances via per-atom neighbours
    dmat_ca_heavy = np.linalg.norm(
        ca_pos[:, None, :] - pos[None, :, :], axis=-1)
    same = res_idx[None, :] == np.arange(n_res)[:, None]
    dmat_ca_heavy[same] = np.inf
    srt = np.sort(dmat_ca_heavy, axis=1)
    F["nearest_inter"] = srt[:, 0]
    F["nearest3_inter_mean"] = srt[:, :3].mean(axis=1)
    F["nbr_near_contact_mean"] = np.where(
        np.isfinite(srt[:, 0]), np.minimum(srt[:, 0], 12.0), 12.0)

    # sidechain centroid / tip packing and clash
    for i, amap in enumerate(amaps):
        rn = resnames[i]
        sc_atoms = [hi for name, hi in amap.items() if name not in BACKBONE]
        F["n_sc_heavy"][i] = len(sc_atoms)
        F["n_rotatable"][i] = N_ROTATABLE.get(rn, 1)
        F["kd_hydro"][i] = KD_HYDRO.get(rn, 0.0)
        F["res_volume"][i] = RES_VOLUME.get(rn, 140.0)
        if not sc_atoms:
            continue
        sc_pos = pos[sc_atoms]
        cen = sc_pos.mean(axis=0)
        F["sc_pack6"][i] = len(heavy_tree.query_ball_point(cen, r=6.0))
        F["sc_pack10"][i] = len(heavy_tree.query_ball_point(cen, r=10.0))
        fourth = CHI1_FOURTH.get(rn)
        tip = amap.get(fourth) if fourth else sc_atoms[-1]
        F["sc_length"][i] = np.linalg.norm(pos[tip] - pos[amap["CA"]])
        F["tip_pack6"][i] = len(heavy_tree.query_ball_point(pos[tip], r=6.0))
        d_tip = np.linalg.norm(pos - pos[tip], axis=1)
        d_tip[res_idx == i] = np.inf
        F["tip_contacts45"][i] = float(np.sum(d_tip < 4.5))
        d_sc = np.linalg.norm(sc_pos[:, None, :] - pos[None, :, :], axis=-1)
        other = res_idx != i
        d_sc[:, ~other] = np.inf
        margin = d_sc - (radii[np.array(sc_atoms)][:,
                        None] + radii[None, :])
        F["sc_clash_margin"][i] = margin.min() if np.isfinite(margin).any() \
            else 5.0

    # CA-sphere occlusion (free directions around CA at radius 5 A)
    for i in range(n_res):
        pts = ca_pos[i] + 5.0 * SPHERE_PTS
        js = np.array(ball10[i], dtype=np.int64)
        js = js[res_idx[js] != i]
        if len(js) == 0:
            F["ca_occlusion"][i] = 0.0
            continue
        diff = pts[:, None, :] - pos[js][None, :, :]
        occ = ((diff * diff).sum(-1) < (radii[js] ** 2)[None, :]).any(1)
        F["ca_occlusion"][i] = occ.mean()
    F["loc_occlusion_mean"] = np.array([
        F["ca_occlusion"][nbr8[i]].mean() for i in range(n_res)])

    # neighbourhood anisotropy (CA within 10 A)
    nbr10 = ca_tree.query_ball_point(ca_pos, r=10.0)
    for i in range(n_res):
        nb = [j for j in nbr10[i] if j != i]
        if len(nb) < 3:
            F["nbr_aniso"][i] = 0.0
            F["nbr_centroid_off"][i] = 0.0
            continue
        pts = ca_pos[nb] - ca_pos[i]
        F["nbr_centroid_off"][i] = np.linalg.norm(pts.mean(axis=0))
        cov = np.cov(pts.T)
        ev = np.linalg.eigvalsh(cov)
        F["nbr_aniso"][i] = ev[0] / max(ev[-1], 1e-6)

    # ---- backbone geometry
    for i in range(n_res):
        if 0 < i < n_res - 1:
            v1 = ca_pos[i - 1] - ca_pos[i]
            v2 = ca_pos[i + 1] - ca_pos[i]
            cosang = np.dot(v1, v2) / max(np.linalg.norm(v1)
                                          * np.linalg.norm(v2), 1e-8)
            F["ca_bend_deg"][i] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        for k, key in ((2, "ca_dist_i2"), (3, "ca_dist_i3"),
                       (4, "ca_dist_i4")):
            if i + k < n_res:
                F[key][i] = np.linalg.norm(ca_pos[i + k] - ca_pos[i])
            elif i - k >= 0:
                F[key][i] = np.linalg.norm(ca_pos[i] - ca_pos[i - k])
            else:
                F[key][i] = 0.0
    F["seq_term_dist"] = np.minimum(np.arange(n_res),
                                    np.arange(n_res)[::-1]).astype(float)

    # ---- chi1 / chi2
    for i, amap in enumerate(amaps):
        rn = resnames[i]
        fourth = CHI1_FOURTH.get(rn)
        if fourth and all(k in amap for k in ("N", "CA", "CB", fourth)):
            chi1 = dihedrals(pos[amap["N"]][None], pos[amap["CA"]][None],
                             pos[amap["CB"]][None],
                             pos[amap[fourth]][None])[0]
            to_b = min(chi1 % 120.0, 120.0 - (chi1 % 120.0))
            F["chi1_to_boundary"][i] = to_b
            F["chi1_to_center"][i] = 60.0 - to_b
        if rn in CHI2_FOURTH and all(
                k in amap for k in ("CA", "CB", CHI1_FOURTH.get(rn, ""),
                                    CHI2_FOURTH[rn])):
            chi2 = dihedrals(pos[amap["CA"]][None], pos[amap["CB"]][None],
                             pos[amap[CHI1_FOURTH[rn]]][None],
                             pos[amap[CHI2_FOURTH[rn]]][None])[0]
            F["chi2_sin"][i] = np.sin(np.radians(chi2))
            F["chi2_cos"][i] = np.cos(np.radians(chi2))
            F["has_chi2"][i] = 1.0

    # ---- phi / psi and secondary structure (continuous energies)
    E, hb, struct, r_ON = dssp_energy_matrix(pos, amaps)
    # donor j: column j of E (N of j to O of i); acceptor i: row i
    E_masked = np.where(hb, E, np.inf)
    F["hb_e_donor"] = np.where(np.isfinite(E_masked.min(axis=0)),
                               E_masked.min(axis=0), 0.0)
    F["hb_e_acceptor"] = np.where(np.isfinite(E_masked.min(axis=1)),
                                  E_masked.min(axis=1), 0.0)
    F["hb_e_best"] = np.minimum(F["hb_e_donor"], F["hb_e_acceptor"])
    F["hb_e_sum"] = np.where(hb, E, 0.0).sum(axis=0) \
        + np.where(hb, E, 0.0).sum(axis=1)
    F["hb_n_bonds"] = hb.sum(axis=0) + hb.sum(axis=1)
    on_masked = np.where(hb, r_ON, np.inf)
    best_on = np.minimum(on_masked.min(axis=0), on_masked.min(axis=1))
    F["hb_partner_on_dist"] = np.where(np.isfinite(best_on), best_on, 8.0)
    run_len, run_edge = _run_stats(struct)
    F["run_len_state"] = run_len
    F["run_edge_dist"] = run_edge
    phi = np.zeros(n_res)
    psi = np.zeros(n_res)
    c_idx = np.array([a["C"] for a in amaps])
    n_idx = np.array([a["N"] for a in amaps])
    if n_res >= 3:
        idx = np.arange(1, n_res)
        phi[idx] = dihedrals(pos[c_idx[idx - 1]], pos[n_idx[idx]],
                             pos[ca_idx_arr[idx]], pos[c_idx[idx]])
        idx2 = np.arange(0, n_res - 1)
        psi[idx2] = dihedrals(pos[n_idx[idx2]], pos[ca_idx_arr[idx2]],
                              pos[c_idx[idx2]], pos[n_idx[idx2 + 1]])
    F["psi_sin"] = np.sin(np.radians(psi))
    F["psi_cos"] = np.cos(np.radians(psi))

    def _circ_dist(a, b):
        return np.abs((a - b + 180.0) % 360.0 - 180.0)

    F["rama_dist_helix"] = np.sqrt(_circ_dist(phi, -57.0) ** 2
                                   + _circ_dist(psi, -47.0) ** 2)
    F["rama_dist_sheet"] = np.sqrt(_circ_dist(phi, -139.0) ** 2
                                   + _circ_dist(psi, 135.0) ** 2)
    for w, key in ((2, "seqwin_ss_m2"), (4, "seqwin_ss_m4")):
        for i in range(n_res):
            lo, hi = max(0, i - w), min(n_res, i + w + 1)
            F[key][i] = struct[lo:hi].mean()
    o_idx = np.array([a["O"] for a in amaps])
    for i in range(n_res):
        if i + 4 < n_res:
            F["helix_on_dist_i4"][i] = np.linalg.norm(
                pos[o_idx[i]] - pos[n_idx[i + 4]])
            F["ca_dist_i4_helix_ref"][i] = F["ca_dist_i4"][i]
        else:
            F["helix_on_dist_i4"][i] = 8.0

    X = np.column_stack([F[name] for name in FEATURE_NAMES]).astype(np.float32)
    X[~np.isfinite(X)] = 0.0
    return X, list(FEATURE_NAMES), resnames


def phenomenon_matrix(X, feature_names, phenomenon):
    """Select the hypothesised feature columns for one phenomenon."""
    cols = []
    for g in PHENOMENON_GROUPS[phenomenon]:
        for name in GROUP_FEATURES[g]:
            if name not in cols:
                cols.append(name)
    idx = [feature_names.index(c) for c in cols]
    return X[:, idx], cols
