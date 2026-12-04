"""Per-residue physical features for the 7 fluctuation phenomena.

Computes, from the t=0 structure only, per-residue features that go
beyond the 18 static features already present in the public Ramac code
(res_X in probe_t4m2_19mode.build_t4m2_extra_static).

Dependencies: numpy + scipy only (no MDAnalysis), so it runs unchanged
on this VM and on Google Colab.

Definitions reused exactly from the public code / base label code:
- rSASA: Shrake-Rupley, 42-point Fibonacci sphere, probe 1.4 A,
  vdW radii C 1.70 / N 1.55 / O 1.52 / S 1.80 A, Tien et al. 2013 max ASA.
  Computed on raw coordinates (no minimum image), as in gen_labels.py.
- Secondary structure: Kabsch-Sander backbone H-bond energy
  (structured = helix/sheet patterns of compute_dssp_structured),
  also on raw coordinates.
- chi1: N-CA-CB-X with the same fourth-atom table as the public code.
- Neighbourhood / packing distances use the minimum-image convention
  when a periodic box is supplied (orthorhombic boxes), matching the
  base code's CA distance matrix.

No future information is used anywhere: every quantity is a function of
the t=0 coordinates alone. No pre-prediction MD is used.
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
CHI2_FOURTH = {  # chi2 = CA-CB-CG-X
    "ARG": "CD", "ASN": "OD1", "ASP": "OD1", "GLN": "CD", "GLU": "CD",
    "HIS": "ND1", "ILE": "CD1", "LEU": "CD1", "LYS": "CD", "MET": "SD",
    "PHE": "CD1", "TRP": "CD1", "TYR": "CD1",
}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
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
N_ROTATABLE = {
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
    """Kabsch-Sander H-bond energy matrix and structured flags, same
    formula and pattern rules as the public code. Residues without a
    full backbone never form bonds. Returns (E, hb, struct, r_ON)."""
    n = len(amaps)
    valid = np.array([all(k in a for k in ("N", "CA", "C", "O"))
                      for a in amaps])
    n_idx = np.array([a.get("N", 0) for a in amaps])
    ca_idx = np.array([a.get("CA", 0) for a in amaps])
    c_idx = np.array([a.get("C", 0) for a in amaps])
    o_idx = np.array([a.get("O", 0) for a in amaps])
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
                      - 1.0 / np.maximum(r_OH, 0.5)
                      - 1.0 / np.maximum(r_CN, 0.5))
    hb = (E < -0.5) & (r_ON < 5.5)
    hb[0, :] = False
    hb &= valid[:, None] & valid[None, :]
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
    struct[~valid] = 0
    return E, hb, struct, r_ON


def _run_stats(binary):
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


# ---------------------------------------------------------------- parsing
def parse_pdb(path):
    """Parse heavy atoms from a PDB file into the array form used by
    compute_features_arrays. Residues are kept in file order."""
    atoms = []
    order, seen = [], set()
    with open(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            aname = line[12:16].strip()
            if aname.startswith("H") or (len(aname) > 1 and aname[0].isdigit()
                                         and aname[1] == "H"):
                continue
            resname = ALIASES.get(line[17:20].strip(), line[17:20].strip())
            if resname not in MAX_ASA:
                continue  # skip waters / ligands, as the public code does
            key = (line[21], line[22:26].strip(), line[26].strip())
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]),
                                float(line[46:54])])
            except ValueError:
                continue
            elem = (line[76:78].strip().upper()[:1] or aname[0].upper())
            if key not in seen:
                seen.add(key)
                order.append(key)
            atoms.append((key, resname, aname, xyz, elem))
    idx_of = {k: i for i, k in enumerate(order)}
    resname_of = {}
    pos, res_idx, names, elems = [], [], [], []
    amaps = [dict() for _ in order]
    for key, resname, aname, xyz, elem in atoms:
        ri = idx_of[key]
        resname_of[ri] = resname
        if aname in amaps[ri]:
            continue
        amaps[ri][aname] = len(pos)
        pos.append(xyz)
        res_idx.append(ri)
        names.append(aname)
        elems.append(elem)
    return {
        "pos": np.asarray(pos, dtype=np.float64),
        "res_idx": np.asarray(res_idx, dtype=np.int32),
        "atom_names": names,
        "elements": elems,
        "resnames": [resname_of[i] for i in range(len(order))],
        "amaps": amaps,
        "n_res": len(order),
        "box_lengths": None,
    }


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
    # pocket2 (relations inside the neighbourhood, F004)
    "nbr_pair_ca_mean", "nbr_pair_ca_std", "nbr_pair_ca_max",
    "nbr_internal_contact_frac", "nbr_weakest_link",
    "nbr_heavy_contact_density", "nbr_seq_frac",
    "nbr_center_heavy_min_mean",
    # context (whole-protein and long sequence window, F008)
    "prot_n_res_log", "prot_mean_rsasa", "prot_mean_pack10",
    "prot_struct_frac", "prot_mean_hb",
    "win8_rsasa_mean", "win8_pack_mean",
    "rsasa_minus_protmean", "pack10_minus_protmean", "term_dist_3d",
    # elec (charges and side-chain H-bond partners, F010)
    "res_charge", "nbr_charge_sum", "nbr_pos_count", "nbr_neg_count",
    "nearest_pos_dist", "nearest_neg_dist", "salt_partner_dist",
    "win4_charged_frac", "sc_donor_near", "sc_acceptor_near",
    "sc_hb_partner_res",
    # rotcf (counterfactual rotated side-chain states, F011)
    "rot_clash_plus", "rot_clash_minus", "rot_contacts_plus",
    "rot_contacts_minus", "rot_mindist_plus", "rot_mindist_minus",
    "rot_contacts_best_delta", "rot_clash_best",
    # gnm (Gaussian network model fluctuations from t0, F012)
    "gnm_msf_rel", "gnm_msf_rank", "gnm_nbr_msf_rel",
    "gnm_msf_minus_nbr", "gnm_corr_nbr", "gnm_slow1_abs",
    "gnm_slow2_abs",
    # gnm2 (weighted springs and wider cutoff, F013)
    "gnm_msf_rel_w", "gnm_corr_nbr_w", "gnm_msf_rel_c10",
    "gnm_slow1_abs_w",
    # anm (anisotropic network model, F015)
    "anm_msf_rel", "anm_radial_frac", "anm_nbr_couple",
    "anm_slow1_radial",
    # void (grid-based empty-space near the residue, F016)
    "void_count", "void_frac", "void_cluster_max", "void_nbr_mean",
]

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
    "pocket2": FEATURE_NAMES[59:67],
    "context": FEATURE_NAMES[67:77],
    "elec": FEATURE_NAMES[77:88],
    "rotcf": FEATURE_NAMES[88:96],
    "gnm": FEATURE_NAMES[96:103],
    "gnm2": FEATURE_NAMES[103:107],
    "anm": FEATURE_NAMES[107:111],
    "void": FEATURE_NAMES[111:115],
}


def compute_features_arrays(pos, elements, res_idx, atom_names, resnames,
                            amaps, box_lengths=None):
    """Core computation. pos: (n_atoms, 3) heavy-atom coordinates at t=0.
    amaps: per-residue dict atom_name -> row index into pos.
    box_lengths: (3,) orthorhombic box lengths or None."""
    pos = np.asarray(pos, dtype=np.float64)
    res_idx = np.asarray(res_idx)
    n_res = len(resnames)
    radii = np.array([VDW_R.get(str(e).upper()[:1], 1.70) for e in elements])
    is_bb = np.array([n in BACKBONE for n in atom_names])
    L = None if box_lengths is None else np.asarray(box_lengths, float)

    def mic(diff):
        if L is None:
            return diff
        return diff - L * np.rint(diff / L)

    def dists_from(point):
        return np.linalg.norm(mic(pos - point), axis=1)

    # CA positions (fallback: residue heavy centroid)
    ca_pos = np.zeros((n_res, 3))
    has_ca = np.zeros(n_res, dtype=bool)
    for i, a in enumerate(amaps):
        if "CA" in a:
            ca_pos[i] = pos[a["CA"]]
            has_ca[i] = True
        else:
            rows = np.where(res_idx == i)[0]
            ca_pos[i] = pos[rows].mean(axis=0) if len(rows) else 0.0
    ca_idx_arr = np.array([a.get("CA", 0) for a in amaps])

    F = {name: np.zeros(n_res) for name in FEATURE_NAMES}

    # ---- SASA (raw coordinates, as in the label code)
    asa = per_atom_asa(pos, radii)
    max_asa = np.array([MAX_ASA.get(r, 180.0) for r in resnames])
    tot = np.bincount(res_idx, weights=asa, minlength=n_res)
    bb = np.bincount(res_idx, weights=asa * is_bb, minlength=n_res)
    sc_asa = tot - bb
    rsasa = tot / np.maximum(max_asa, 1.0)
    F["rsasa_bb"] = bb / np.maximum(max_asa, 1.0)
    F["rsasa_sc"] = sc_asa / np.maximum(max_asa, 1.0)
    F["sc_sasa_frac"] = sc_asa / np.maximum(tot, 1e-6)

    # ---- CA neighbourhood from the minimum-image CA distance matrix
    ca_mat = np.linalg.norm(mic(ca_pos[:, None, :] - ca_pos[None, :, :]),
                            axis=-1)
    nbr8 = [list(np.where(ca_mat[i] <= 8.0)[0]) for i in range(n_res)]
    nbr8_other = [[j for j in nb if j != i] for nb in nbr8]
    deg8 = np.array([len(x) for x in nbr8_other], dtype=float)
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
        d = ca_mat[i, nb]
        w = 1.0 / np.maximum(d, 1.0)
        F["nbr_rsasa_wmean"][i] = np.sum(w * vals) / np.sum(w)
        F["nbr_mid_count"][i] = float(np.sum((vals >= 0.15) & (vals <= 0.35)))
        F["nbr_buried_deficit"][i] = np.sum(np.maximum(0.25 - vals, 0.0))
        F["nbr_exposed_excess"][i] = np.sum(np.maximum(vals - 0.25, 0.0))
        F["nbr_pack_std"][i] = deg8[nbr8_other[i]].std() if nbr8_other[i] \
            else 0.0

    # ---- heavy-atom packing (minimum image)
    dmat_ca_heavy = np.linalg.norm(
        mic(ca_pos[:, None, :] - pos[None, :, :]), axis=-1)
    dmat_ca_heavy[res_idx[None, :] == np.arange(n_res)[:, None]] = np.inf
    srt = np.sort(dmat_ca_heavy, axis=1)
    F["nearest_inter"] = srt[:, 0]
    F["nearest3_inter_mean"] = srt[:, :3].mean(axis=1)
    F["nbr_near_contact_mean"] = np.minimum(srt[:, 0], 12.0)
    near10 = dmat_ca_heavy <= 10.0
    F["coord_smooth8"] = (np.where(near10,
                                   np.exp(-(dmat_ca_heavy / 8.0) ** 2),
                                   0.0)).sum(axis=1)

    for i, amap in enumerate(amaps):
        rn = resnames[i]
        sc_atoms = [hi for name, hi in amap.items() if name not in BACKBONE]
        F["n_sc_heavy"][i] = len(sc_atoms)
        F["n_rotatable"][i] = N_ROTATABLE.get(rn, 1)
        F["kd_hydro"][i] = KD_HYDRO.get(rn, 0.0)
        F["res_volume"][i] = RES_VOLUME.get(rn, 140.0)
        if not sc_atoms:
            continue
        cen = pos[sc_atoms].mean(axis=0)
        dc = dists_from(cen)
        F["sc_pack6"][i] = float(np.sum(dc < 6.0))
        F["sc_pack10"][i] = float(np.sum(dc < 10.0))
        fourth = CHI1_FOURTH.get(rn)
        tip = amap.get(fourth) if fourth else sc_atoms[-1]
        if "CA" in amap:
            F["sc_length"][i] = np.linalg.norm(mic(pos[tip] - pos[amap["CA"]]))
        d_tip = dists_from(pos[tip])
        d_tip[res_idx == i] = np.inf
        F["tip_pack6"][i] = float(np.sum(dists_from(pos[tip]) < 6.0))
        F["tip_contacts45"][i] = float(np.sum(d_tip < 4.5))
        d_sc = np.linalg.norm(
            mic(pos[sc_atoms][:, None, :] - pos[None, :, :]), axis=-1)
        d_sc[:, res_idx == i] = np.inf
        margin = d_sc - (radii[np.array(sc_atoms)][:,
                         None] + radii[None, :])
        F["sc_clash_margin"][i] = margin.min() if np.isfinite(margin).any() \
            else 5.0

    # CA-sphere occlusion (free directions around CA at radius 5 A)
    for i in range(n_res):
        pts = ca_pos[i] + 5.0 * SPHERE_PTS
        diff = mic(pts[:, None, :] - pos[None, :, :])
        diff[:, res_idx == i, :] = np.inf
        occ = ((diff * diff).sum(-1) < (radii ** 2)[None, :]).any(1)
        F["ca_occlusion"][i] = occ.mean()
    F["loc_occlusion_mean"] = np.array([
        F["ca_occlusion"][nbr8[i]].mean() for i in range(n_res)])

    # ---- pocket2: relations inside the 8 A neighbourhood
    rows_by_res = [np.where(res_idx == i)[0] for i in range(n_res)]

    def _pair_heavy_stats(a, b):
        """(min distance, n atom pairs < 4.5 A) between residues a and b."""
        pa, pb = pos[rows_by_res[a]], pos[rows_by_res[b]]
        d = np.linalg.norm(mic(pa[:, None, :] - pb[None, :, :]), axis=-1)
        return float(d.min()), int((d < 4.5).sum())

    for i in range(n_res):
        nb = nbr8[i]
        others = [j for j in nb if j != i]
        if len(nb) >= 2:
            sub = ca_mat[np.ix_(nb, nb)]
            iu = np.triu_indices(len(nb), k=1)
            pair_d = sub[iu]
            F["nbr_pair_ca_mean"][i] = pair_d.mean()
            F["nbr_pair_ca_std"][i] = pair_d.std()
            F["nbr_pair_ca_max"][i] = pair_d.max()
            F["nbr_internal_contact_frac"][i] = float(
                np.mean(pair_d <= 8.0))
            weakest = 0.0
            for a in range(len(nb)):
                row = np.delete(sub[a], a)
                if len(row):
                    weakest = max(weakest, float(row.min()))
            F["nbr_weakest_link"][i] = weakest
            contacts = 0
            npairs = 0
            for x in range(len(nb)):
                for y in range(x + 1, len(nb)):
                    _, c = _pair_heavy_stats(nb[x], nb[y])
                    contacts += c
                    npairs += 1
            F["nbr_heavy_contact_density"][i] = contacts / max(npairs, 1)
        if others:
            F["nbr_seq_frac"][i] = float(np.mean(
                [abs(j - i) <= 2 for j in others]))
            mins = [_pair_heavy_stats(i, j)[0] for j in others]
            F["nbr_center_heavy_min_mean"][i] = float(np.mean(mins))

    # (context features are computed at the end of this function,
    # after the secondary-structure quantities exist)

    # neighbourhood anisotropy (CA within 10 A, minimum image)
    for i in range(n_res):
        nb = [j for j in np.where(ca_mat[i] <= 10.0)[0] if j != i]
        if len(nb) < 3:
            continue
        pts = mic(ca_pos[nb] - ca_pos[i])
        F["nbr_centroid_off"][i] = np.linalg.norm(pts.mean(axis=0))
        ev = np.linalg.eigvalsh(np.cov(pts.T))
        F["nbr_aniso"][i] = ev[0] / max(ev[-1], 1e-6)

    # ---- backbone geometry
    for i in range(n_res):
        if 0 < i < n_res - 1 and has_ca[i - 1:i + 2].all():
            v1 = mic(ca_pos[i - 1] - ca_pos[i])
            v2 = mic(ca_pos[i + 1] - ca_pos[i])
            cosang = np.dot(v1, v2) / max(np.linalg.norm(v1)
                                          * np.linalg.norm(v2), 1e-8)
            F["ca_bend_deg"][i] = np.degrees(
                np.arccos(np.clip(cosang, -1, 1)))
        for k, key in ((2, "ca_dist_i2"), (3, "ca_dist_i3"),
                       (4, "ca_dist_i4")):
            if i + k < n_res:
                F[key][i] = ca_mat[i, i + k]
            elif i - k >= 0:
                F[key][i] = ca_mat[i, i - k]
    F["seq_term_dist"] = np.minimum(np.arange(n_res),
                                    np.arange(n_res)[::-1]).astype(float)

    # ---- chi1 / chi2 (raw coordinates)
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
        if rn in CHI2_FOURTH and CHI1_FOURTH.get(rn) in amap and all(
                k in amap for k in ("CA", "CB", CHI2_FOURTH[rn])):
            chi2 = dihedrals(pos[amap["CA"]][None], pos[amap["CB"]][None],
                             pos[amap[CHI1_FOURTH[rn]]][None],
                             pos[amap[CHI2_FOURTH[rn]]][None])[0]
            F["chi2_sin"][i] = np.sin(np.radians(chi2))
            F["chi2_cos"][i] = np.cos(np.radians(chi2))
            F["has_chi2"][i] = 1.0

    # ---- phi / psi and secondary structure (raw coordinates)
    E, hb, struct, r_ON = dssp_energy_matrix(pos, amaps)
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
    valid_bb = np.array([all(k in a for k in ("N", "CA", "C", "O"))
                         for a in amaps])
    c_idx = np.array([a.get("C", 0) for a in amaps])
    n_idx = np.array([a.get("N", 0) for a in amaps])
    o_idx = np.array([a.get("O", 0) for a in amaps])
    if n_res >= 3:
        idx = np.where(valid_bb[1:] & valid_bb[:-1])[0] + 1
        if len(idx):
            phi[idx] = dihedrals(pos[c_idx[idx - 1]], pos[n_idx[idx]],
                                 pos[ca_idx_arr[idx]], pos[c_idx[idx]])
        idx2 = np.where(valid_bb[:-1] & valid_bb[1:])[0]
        if len(idx2):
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
    for i in range(n_res):
        if i + 4 < n_res and valid_bb[i] and valid_bb[i + 4]:
            F["helix_on_dist_i4"][i] = np.linalg.norm(
                pos[o_idx[i]] - pos[n_idx[i + 4]])
            F["ca_dist_i4_helix_ref"][i] = F["ca_dist_i4"][i]
        else:
            F["helix_on_dist_i4"][i] = 8.0

    # ---- context: whole-protein values and long sequence windows
    F["prot_n_res_log"][:] = float(np.log(n_res))
    F["prot_mean_rsasa"][:] = float(rsasa.mean())
    F["prot_mean_pack10"][:] = float(F["sc_pack10"].mean())
    F["prot_struct_frac"][:] = float(np.mean(struct))
    F["prot_mean_hb"][:] = float(F["hb_n_bonds"].mean())

    def _win_mean(v, w=8):
        c = np.concatenate([[0.0], np.cumsum(v)])
        idx = np.arange(n_res)
        lo = np.maximum(0, idx - w)
        hi = np.minimum(n_res, idx + w + 1)
        return (c[hi] - c[lo]) / (hi - lo)

    F["win8_rsasa_mean"] = _win_mean(rsasa)
    F["win8_pack_mean"] = _win_mean(F["sc_pack6"])
    F["rsasa_minus_protmean"] = rsasa - rsasa.mean()
    F["pack10_minus_protmean"] = F["sc_pack10"] - F["sc_pack10"].mean()
    d_end0 = np.linalg.norm(mic(ca_pos - ca_pos[0]), axis=1)
    d_end1 = np.linalg.norm(mic(ca_pos - ca_pos[-1]), axis=1)
    F["term_dist_3d"] = np.minimum(d_end0, d_end1)

    # ---- elec: charges and side-chain H-bond partners
    CHARGE = {"ASP": -1.0, "GLU": -1.0, "LYS": 1.0, "ARG": 1.0,
              "HIS": 0.5}
    charge = np.array([CHARGE.get(rn, 0.0) for rn in resnames])
    F["res_charge"] = charge
    for i in range(n_res):
        nb = nbr8[i]
        F["nbr_charge_sum"][i] = float(charge[nb].sum())
        F["nbr_pos_count"][i] = float(np.sum(charge[nb] > 0))
        F["nbr_neg_count"][i] = float(np.sum(charge[nb] < 0))
        lo, hi = max(0, i - 4), min(n_res, i + 5)
        F["win4_charged_frac"][i] = float(np.mean(charge[lo:hi] != 0))
    pos_idx = np.where(charge > 0)[0]
    neg_idx = np.where(charge < 0)[0]
    for i in range(n_res):
        F["nearest_pos_dist"][i] = float(
            ca_mat[i, pos_idx].min()) if len(pos_idx) else 25.0
        F["nearest_neg_dist"][i] = float(
            ca_mat[i, neg_idx].min()) if len(neg_idx) else 25.0
        if charge[i] > 0 and len(neg_idx):
            F["salt_partner_dist"][i] = float(ca_mat[i, neg_idx].min())
        elif charge[i] < 0 and len(pos_idx):
            F["salt_partner_dist"][i] = float(ca_mat[i, pos_idx].min())
        else:
            F["salt_partner_dist"][i] = 25.0
    F["nearest_pos_dist"] = np.minimum(F["nearest_pos_dist"], 25.0)
    F["nearest_neg_dist"] = np.minimum(F["nearest_neg_dist"], 25.0)

    bb_names = {"N", "CA", "C", "O"}
    sc_rows = [np.where((res_idx == i) &
                         np.array([atom_names[k] not in bb_names
                                   for k in range(len(atom_names))]))[0]
               for i in range(n_res)]

    def _is_donor(k):
        nm = atom_names[k]
        return (nm.startswith("N") and nm != "N") or \
            nm in ("OG", "OG1", "OH")

    def _is_acceptor(k):
        nm = atom_names[k]
        return (nm.startswith("O") and nm != "O") or nm in ("ND1", "NE2")

    donor_rows = np.array([k for k in range(len(atom_names))
                           if _is_donor(k)], dtype=int)
    acceptor_rows = np.array([k for k in range(len(atom_names))
                              if _is_acceptor(k)], dtype=int)
    for i in range(n_res):
        own = sc_rows[i]
        if len(own) == 0:
            continue
        partners = set()
        for rows, key in ((donor_rows, "sc_donor_near"),
                          (acceptor_rows, "sc_acceptor_near")):
            if len(rows) == 0:
                continue
            other = rows[res_idx[rows] != i]
            if len(other) == 0:
                continue
            d = np.linalg.norm(
                mic(pos[own][:, None, :] - pos[other][None, :, :]),
                axis=-1)
            close = d < 3.5
            F[key][i] = float(close.any(axis=0).sum())
            partners |= set(res_idx[other[close.any(axis=0)]].tolist())
        F["sc_hb_partner_res"][i] = float(len(partners))

    # ---- rotcf: side chain rotated by +-120 degrees around CA-CB
    heavy_mask = elements != "H"
    for i in range(n_res):
        a = amaps[i]
        if "CA" not in a or "CB" not in a:
            continue
        beyond = [k for nm, k in a.items()
                  if nm not in ("N", "CA", "C", "O", "CB")]
        if not beyond:
            continue
        p_ca, p_cb = pos[a["CA"]], pos[a["CB"]]
        axis = p_cb - p_ca
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        others = np.where(heavy_mask & (res_idx != i))[0]
        other_pos = pos[others]
        own_cur = pos[beyond]
        d_cur = np.linalg.norm(
            mic(own_cur[:, None, :] - other_pos[None, :, :]), axis=-1)
        cur_contacts = int((d_cur < 4.5).sum())
        stats = {}
        for label, deg in (("plus", 120.0), ("minus", -120.0)):
            th = np.radians(deg)
            v = own_cur - p_ca
            rot = (v * np.cos(th)
                   + np.cross(axis, v) * np.sin(th)
                   + axis * (v @ axis)[:, None] * (1 - np.cos(th)))
            rp = rot + p_ca
            d = np.linalg.norm(
                mic(rp[:, None, :] - other_pos[None, :, :]), axis=-1)
            stats[label] = (int((d < 2.4).sum()), int((d < 4.5).sum()),
                            float(d.min()))
        F["rot_clash_plus"][i], F["rot_contacts_plus"][i], \
            F["rot_mindist_plus"][i] = stats["plus"]
        F["rot_clash_minus"][i], F["rot_contacts_minus"][i], \
            F["rot_mindist_minus"][i] = stats["minus"]
        F["rot_contacts_best_delta"][i] = float(
            max(stats["plus"][1], stats["minus"][1]) - cur_contacts)
        F["rot_clash_best"][i] = float(
            min(stats["plus"][0], stats["minus"][0]))

    # ---- gnm: Gaussian network model on CA positions (cutoff 7.5 A)
    if n_res >= 4:
        contact = (ca_mat <= 7.5) & ~np.eye(n_res, dtype=bool)
        gamma = -contact.astype(float)
        np.fill_diagonal(gamma, contact.sum(axis=1))
        evals, evecs = np.linalg.eigh(gamma)
        inv = np.zeros_like(evals)
        keep = evals > 1e-6
        inv[keep] = 1.0 / evals[keep]
        cov = (evecs * inv) @ evecs.T
        msf = np.maximum(np.diag(cov), 0.0)
        msf_rel = msf / (msf.mean() + 1e-12)
        F["gnm_msf_rel"] = msf_rel
        F["gnm_msf_rank"] = np.argsort(np.argsort(msf)) / max(n_res - 1, 1)
        sd = np.sqrt(np.maximum(np.outer(msf, msf), 1e-12))
        corr = cov / sd
        for i in range(n_res):
            nb = nbr8[i]
            F["gnm_nbr_msf_rel"][i] = float(msf_rel[nb].mean())
            F["gnm_msf_minus_nbr"][i] = float(
                msf_rel[i] - msf_rel[nb].mean())
            F["gnm_corr_nbr"][i] = float(corr[i, nb].mean())
        order = np.argsort(evals)
        slow = [k for k in order if evals[k] > 1e-6][:2]
        if len(slow) >= 1:
            F["gnm_slow1_abs"] = np.abs(evecs[:, slow[0]])
        if len(slow) >= 2:
            F["gnm_slow2_abs"] = np.abs(evecs[:, slow[1]])

        def _gnm_from_gamma(g):
            ev, evec = np.linalg.eigh(g)
            iv = np.zeros_like(ev)
            kp = ev > 1e-6
            iv[kp] = 1.0 / ev[kp]
            cv = (evec * iv) @ evec.T
            ms = np.maximum(np.diag(cv), 0.0)
            return ev, evec, cv, ms

        # distance-weighted springs, cutoff 7.5 A
        w = np.where(contact, 1.0 / np.maximum(ca_mat, 1.0) ** 2, 0.0)
        gamma_w = -w
        np.fill_diagonal(gamma_w, w.sum(axis=1))
        evw, evecw, covw, msfw = _gnm_from_gamma(gamma_w)
        msfw_rel = msfw / (msfw.mean() + 1e-12)
        F["gnm_msf_rel_w"] = msfw_rel
        sdw = np.sqrt(np.maximum(np.outer(msfw, msfw), 1e-12))
        corrw = covw / sdw
        for i in range(n_res):
            F["gnm_corr_nbr_w"][i] = float(corrw[i, nbr8[i]].mean())
        slow_w = [k for k in np.argsort(evw) if evw[k] > 1e-6]
        if slow_w:
            F["gnm_slow1_abs_w"] = np.abs(evecw[:, slow_w[0]])
        # uniform springs, cutoff 10 A
        contact10 = (ca_mat <= 10.0) & ~np.eye(n_res, dtype=bool)
        gamma10 = -contact10.astype(float)
        np.fill_diagonal(gamma10, contact10.sum(axis=1))
        _, _, _, msf10 = _gnm_from_gamma(gamma10)
        F["gnm_msf_rel_c10"] = msf10 / (msf10.mean() + 1e-12)

    # ---- anm: anisotropic network model (cutoff 12 A)
    if n_res >= 4:
        nn = 3 * n_res
        hess = np.zeros((nn, nn))
        centroid = ca_pos.mean(axis=0)
        for i in range(n_res):
            for j in range(i + 1, n_res):
                dvec = ca_pos[j] - ca_pos[i]
                d2 = float(dvec @ dvec)
                if d2 > 144.0 or d2 < 1e-9:
                    continue
                block = -np.outer(dvec, dvec) / d2
                hess[3*i:3*i+3, 3*j:3*j+3] = block
                hess[3*j:3*j+3, 3*i:3*i+3] = block
                hess[3*i:3*i+3, 3*i:3*i+3] -= block
                hess[3*j:3*j+3, 3*j:3*j+3] -= block
        aev, avec = np.linalg.eigh(hess)
        ainv = np.zeros_like(aev)
        akp = aev > 1e-6
        ainv[akp] = 1.0 / aev[akp]
        acov = (avec * ainv) @ avec.T
        tr = np.array([np.trace(acov[3*i:3*i+3, 3*i:3*i+3])
                       for i in range(n_res)])
        tr = np.maximum(tr, 0.0)
        F["anm_msf_rel"] = tr / (tr.mean() + 1e-12)
        slow_idx = np.where(akp)[0]
        slow_vec = avec[:, slow_idx[0]] if len(slow_idx) else None
        for i in range(n_res):
            u = ca_pos[i] - centroid
            nu = np.linalg.norm(u)
            u = u / nu if nu > 1e-9 else np.zeros(3)
            blk = acov[3*i:3*i+3, 3*i:3*i+3]
            F["anm_radial_frac"][i] = float(
                (u @ blk @ u) / (np.trace(blk) + 1e-12))
            nb = nbr8[i]
            vals = []
            for j in nb:
                cij = acov[3*i:3*i+3, 3*j:3*j+3]
                vals.append(float(np.trace(cij)) /
                            np.sqrt(max(tr[i] * tr[j], 1e-12)))
            F["anm_nbr_couple"][i] = float(np.mean(vals)) if vals else 0.0
            if slow_vec is not None:
                comp = slow_vec[3*i:3*i+3]
                nc = np.linalg.norm(comp)
                F["anm_slow1_radial"][i] = float(
                    abs(comp @ u) / nc) if nc > 1e-12 else 0.0

    # ---- void: empty grid points within 6 A of CA
    # grid offsets in a 6 A ball, spacing 1.5 A
    ax = np.arange(-6.0, 6.01, 1.5)
    gx, gy, gz = np.meshgrid(ax, ax, ax, indexing="ij")
    offs = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    offs = offs[np.linalg.norm(offs, axis=1) <= 6.0]
    for i in range(n_res):
        c = ca_pos[i]
        keep = np.linalg.norm(mic(pos - c), axis=1) <= 9.0
        near = pos[keep]
        r_near = radii[keep]
        pts = c + offs
        d = np.linalg.norm(mic(pts[:, None, :] - near[None, :, :]), axis=2)
        empty = (d >= r_near[None, :]).all(axis=1)
        n_empty = int(empty.sum())
        F["void_count"][i] = n_empty
        F["void_frac"][i] = n_empty / max(len(offs), 1)
        # largest 6-connected cluster among empty points
        idx = np.where(empty)[0]
        if len(idx):
            epos = offs[idx]
            key = {tuple(np.round(p / 1.5).astype(int)): k
                   for k, p in enumerate(epos)}
            seen = np.zeros(len(idx), dtype=bool)
            best = 0
            for k in range(len(idx)):
                if seen[k]:
                    continue
                stack = [k]
                seen[k] = True
                size = 0
                while stack:
                    u = stack.pop()
                    size += 1
                    cell = np.round(epos[u] / 1.5).astype(int)
                    for step in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                 (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        nbk = key.get(tuple(cell + np.array(step)))
                        if nbk is not None and not seen[nbk]:
                            seen[nbk] = True
                            stack.append(nbk)
                best = max(best, size)
            F["void_cluster_max"][i] = best
    for i in range(n_res):
        F["void_nbr_mean"][i] = float(F["void_count"][nbr8[i]].mean())

    X = np.column_stack([F[name] for name in FEATURE_NAMES]).astype(np.float32)
    X[~np.isfinite(X)] = 0.0
    return X


def compute_features(pdb_path):
    """PDB adapter: returns (X, feature_names, resnames)."""
    st = parse_pdb(pdb_path)
    X = compute_features_arrays(st["pos"], st["elements"], st["res_idx"],
                                st["atom_names"], st["resnames"],
                                st["amaps"], st["box_lengths"])
    return X, list(FEATURE_NAMES), st["resnames"]


def phenomenon_matrix(X, feature_names, phenomenon):
    """Select the hypothesised feature columns for one phenomenon."""
    cols = []
    for g in PHENOMENON_GROUPS[phenomenon]:
        for name in GROUP_FEATURES[g]:
            if name not in cols:
                cols.append(name)
    idx = [feature_names.index(c) for c in cols]
    return X[:, idx], cols
