"""G3-03: 指導力は平均距離の絶対値か、ペア間の順位関係か (水素結合の解離)。

G3-01 (水素結合の形成) では、指導の値 (フレーム 0〜10 の平均ペア距離) の
絶対値を捨てて、タンパク質全体の候補の中での順位だけにしても、指導力の
約8割が保存された (絶対値の条件に対する比 0.80〜0.87)。残基を共有する
競合ペアの集合の中だけでの順位では比 0.22〜0.29 にとどまった。
G3-03 の問い: 解離でも同じか。定義は G3-01 と完全に同じで、現象だけを
水素結合の解離に変える。

土台は L2-24 と完全に同一: E01 公開土台 (static20)、同じ候補 (76342 件)、
同じ予測器 (HistGradientBoosting, max_iter=160, lr=0.06, max_leaf_nodes=31,
min_samples_leaf=25, l2=0.15, seed 20261126)、タンパク質で分ける5分割
GroupKFold の OOF 予測、現象=水素結合の解離、予測幅 1/5/10/30/50/90 ns、
回復率 = (条件の AUPRC − static20 の AUPRC) / (full_history の利得)、
pooled と macro の両方、タンパク質単位ブートストラップ 10,000 回 (seed 42)。
データ読み込みも L2-24 と同じ (e01_cache、ファイル名の辞書順、float32、
r1〜r3 を積む)。

指導の値 v は、L2-24 の window_mean_1.0ns と同じく、フレーム 0〜10 の
ペア距離の平均 (S の全11フレームの平均)。

条件 (すべて static20 + 1列):
- window_mean_1.0ns: v そのもの (絶対値の基準条件。L2-24 にもある)。
- rank_global: 読み込みブロック (タンパク質 × レプリカ r1/r2/r3) ごとに、
  v の順位を (順位 − 0.5) / 件数 で 0〜1 に直した値。同点は平均順位。
- rank_compete: ブロックごとに、各ペアについて「そのペアと残基を共有する
  ペア (自分を含む)」の集合の中で v の順位を (順位 − 0.5) / 集合の件数 で
  0〜1 に直した値。残基の共有は cache の r{r}_hb_diss_pair (ペアの両端の
  残基番号) で判定する。集合の件数が 1 のペアは 0.5。同点は平均順位。
- rank_shuffled (対照): rank_global の値をブロック内で無作為に入れ替えた値
  (seed 20261129 で固定)。

順位の向き: v が小さいペアほど順位の値も小さい (v の昇順に順位 1, 2, … を
割り当て、(順位 − 0.5) / 件数 とする)。つまり値が小さいほど「距離が短く、
ブロックの中で相対的に優先されている」ペアである。

前提確認 (L2-24 と同じ。これが崩れたら本測定に進まず止める):
- 候補の総数が E01 の記録 (76342 件) と一致すること。
- 各予測幅で、static_only と full_history の AUPRC (pooled) が E01 の記録
  (A_true_1.0ns_mean) と許容幅 5e-3 以内で一致すること。
- 各予測幅で、window_mean_1.0ns の回復率 (pooled) が E01 の記録と
  許容幅 0.03 以内で一致すること。
- 例外 (5 ns先のみ): L2-24 で回復率が 0.9056 (E01 の記録 0.9473、差 0.0417)
  となり許容幅を超えたが、原因は評価手順の行の順番への敏感さで、
  2026-11-28 に Echizen の判断で受け入れ済み。G3-03 でも 5 ns先だけは、
  AUPRC の照合が通り、回復率が L2-24 の実測値 0.9056 の近く (差 0.01 以内)
  にある場合は、既知のずれとして記録したうえで前提確認を通したものとして
  進める。それ以外の予測幅で落ちた場合と、AUPRC の照合が崩れた場合は止める。

判定の線 (先に固定):
- 主な読み: 各予測幅で、rank_global と rank_compete の回復率 (pooled) を
  window_mean_1.0ns の回復率で割った比。
- rank_global の比が大部分の予測幅で 0.8 以上なら「形成と同じく順位で
  大部分が保存される」、0.5 以下なら「解離では成り立たない」。
- rank_shuffled の回復率が 0 から大きく外れたら漏れの疑いとして報告する。

使い方: run_g3_03.py <horizon_ns> (1/5/10/30/50/90 のどれか1つ)。
予測幅ごとに results.json へ追記し、oof_predictions_<幅>ns.npz を保存する。
全予測幅がそろうと results.csv と per_protein.csv を書く。
実行はローカルVM。sklearn はスレッド数 1 で動かす。
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

MODE = "hb_diss"
CACHE = Path("/home/hatch/workspace/kinescope/work/e01_cache")
E01_RESULTS = Path("/home/hatch/workspace/kinescope/repo/experiments/"
                   "E01_true_short_md_guidance/e01_short_md_results.json")
OUT = Path(__file__).resolve().parent
N_EXPECTED = 76342
CLF_KW = dict(max_iter=160, learning_rate=0.06, max_leaf_nodes=31,
              min_samples_leaf=25, l2_regularization=0.15, random_state=20261126)
BOOT_SEED = 42
N_BOOT = 10000
SHUFFLE_SEED = 20261129
HORIZONS = [1, 5, 10, 30, 50, 90]
HIDX = {h: i for i, h in enumerate(HORIZONS)}
GUIDE = ["window_mean_1.0ns", "rank_global", "rank_compete", "rank_shuffled"]
CONDITIONS = ["static_only", "full_history"] + GUIDE


def hist_stats(S, thr):
    # E01 の hist_stats と同じ定義・同じ型 (float32)。L2-24 からそのまま。
    S = np.asarray(S, dtype=np.float32)
    return np.column_stack([S[:, 0], S.mean(1), S.std(1), S.min(1),
                            S[:, -1] - S[:, 0], (S <= thr).mean(1)]).astype(np.float32)


def rank_norm(a):
    """昇順の平均順位を (順位 - 0.5) / n で 0〜1 に直す。同点は平均順位。"""
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="stable")
    sa = a[order]
    ranks = np.empty(n, dtype=np.float64)
    bounds = np.flatnonzero(np.r_[True, sa[1:] != sa[:-1], True])
    for k in range(len(bounds) - 1):
        i, j = bounds[k], bounds[k + 1] - 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
    return (ranks - 0.5) / n


def compute_rank_columns(v, pairs, blocks):
    """ブロック (タンパク質×レプリカ) 内で rank_global / rank_compete /
    rank_shuffled を計算する。v は float32 の平均距離 (順位はその値で判定)。"""
    v64 = v.astype(np.float64)
    rg = np.empty(len(v), dtype=np.float64)
    rc = np.empty(len(v), dtype=np.float64)
    rs = np.empty(len(v), dtype=np.float64)
    rng = np.random.default_rng(SHUFFLE_SEED)
    for b in np.unique(blocks):
        idx = np.where(blocks == b)[0]
        vb = v64[idx]
        rgb = rank_norm(vb)
        rg[idx] = rgb
        # rank_compete: 残基を共有するペア (自分を含む) の中での順位
        pb = pairs[idx]
        res_to_pos = {}
        for j, (a, c) in enumerate(pb):
            res_to_pos.setdefault(int(a), []).append(j)
            if int(c) != int(a):
                res_to_pos.setdefault(int(c), []).append(j)
        rcb = np.empty(len(idx), dtype=np.float64)
        for j in range(len(idx)):
            a, c = int(pb[j][0]), int(pb[j][1])
            comp = np.union1d(res_to_pos[a], res_to_pos[c])
            if len(comp) == 1:
                rcb[j] = 0.5
            else:
                vc = vb[comp]
                less = int(np.count_nonzero(vc < vb[j]))
                eq = int(np.count_nonzero(vc == vb[j]))
                rank = less + (eq + 1) / 2.0
                rcb[j] = (rank - 0.5) / len(comp)
        rc[idx] = rcb
        rs[idx] = rgb[rng.permutation(len(idx))]
    return (rg.astype(np.float32), rc.astype(np.float32), rs.astype(np.float32))


def load_all():
    # 並べ方は L2-24 / E01 にそろえる: ファイル名の辞書順、r1〜r3 の順に積む
    proteins = sorted(p.stem for p in CACHE.glob("*.npz"))
    Xs, Ss, Ys, Gs, Ps, Bs = [], [], [], [], [], []
    block = 0
    for p in proteins:
        z = np.load(CACHE / f"{p}.npz")
        for r in (1, 2, 3):
            Xs.append(z[f"r{r}_{MODE}_X"].astype(np.float32))
            Ss.append(z[f"r{r}_{MODE}_series"].astype(np.float32))
            Ys.append(z[f"r{r}_{MODE}_y"].astype(np.int64))
            Ps.append(z[f"r{r}_{MODE}_pair"].astype(np.int64))
            Gs.append(np.full(len(Xs[-1]), p))
            Bs.append(np.full(len(Xs[-1]), block, dtype=np.int64))
            block += 1
    X = np.vstack(Xs)
    S = np.vstack(Ss)
    Y = np.vstack(Ys)
    G = np.concatenate(Gs)
    P = np.vstack(Ps)
    B = np.concatenate(Bs)
    assert X.shape[0] == N_EXPECTED, (X.shape, N_EXPECTED)
    assert X.shape[1] == 20 and S.shape[1] == 11 and Y.shape[1] == 6
    assert P.shape == (N_EXPECTED, 2)
    return X, S, Y, G, P, B, proteins


def oof_predict(Xf, y, groups):
    pred = np.zeros(len(y), dtype=np.float64)
    gkf = GroupKFold(5)
    for tr, te in gkf.split(Xf, y, groups):
        m = HistGradientBoostingClassifier(**CLF_KW).fit(Xf[tr], y[tr])
        pred[te] = m.predict_proba(Xf[te])[:, 1]
    return pred


def macro_ap(y, pred, groups, proteins):
    aps = {}
    for p in proteins:
        m = groups == p
        yy = y[m]
        if 0 < yy.sum() < len(yy):
            aps[p] = float(average_precision_score(yy, pred[m]))
    return aps


def ap_numpy(y, score):
    order = np.argsort(-score, kind="stable")
    ys = y[order].astype(np.float64)
    ss = score[order]
    ends = np.flatnonzero(np.r_[ss[:-1] != ss[1:], True])
    tp = np.cumsum(ys)[ends]
    fp = (ends + 1) - tp
    precision = tp / (tp + fp)
    recall_step = np.diff(np.r_[0.0, tp]) / tp[-1]
    return float(np.sum(recall_step * precision))


def load_results():
    p = OUT / "results.json"
    if p.exists():
        return json.loads(p.read_text())
    return {
        "label": "G3-03: HB dissociation, rank-only guidance vs absolute mean distance, E01 public base (static20, 5-fold protein-group CV, OOF). Same base as L2-24. Definitions identical to G3-01 (HB formation), phenomenon changed only.",
        "hypothesis": "G3-01 found that for HB formation, rank within the whole candidate set preserves about 80% of the guidance (ratio 0.80-0.87 to the absolute-value condition), while rank within the residue-sharing competing set preserves only 0.22-0.29. Question: does the same hold for HB dissociation?",
        "guidance_value": "v = mean of the pair distance over frames 0..10 (all 11 frames of S), identical to L2-24 window_mean_1.0ns.",
        "conditions": {
            "window_mean_1.0ns": "static20 + v (absolute value, reference condition)",
            "rank_global": "static20 + (rank of v within the protein x replica block - 0.5) / block size; average ranks for ties; ascending: smaller v gives smaller value",
            "rank_compete": "static20 + (rank of v within the set of pairs sharing a residue with the pair, itself included, within the block - 0.5) / set size; set size 1 gives 0.5; average ranks for ties; ascending; competing set from cache key r{r}_hb_diss_pair endpoint residue numbers",
            "rank_shuffled": "static20 + rank_global values permuted within the block (seed 20261129); negative control",
        },
        "base": {
            "name": "E01 public base: static20 (100% public 20 features, no frozen model), HistGradientBoosting (160 iters, lr 0.06, 31 leaves, min_samples_leaf 25, L2 0.15, seed 20261126), 5-fold GroupKFold by protein, out-of-fold predictions",
            "n_candidates": N_EXPECTED,
            "data_note": "Same re-extracted cache as L2-24 (work/e01_cache), file-name dictionary order, float32, replicas r1-r3 stacked.",
        },
        "decision_rule": "ratio = recovery(rank condition, pooled) / recovery(window_mean_1.0ns, pooled) per horizon. rank_global ratio >= 0.8 at most horizons: rank preserves most of the guidance for dissociation too, as for formation. Ratio <= 0.5: does not hold for dissociation. rank_shuffled recovery far from 0 indicates leakage.",
        "premise_note": "At 5 ns, L2-24's window_mean_1.0ns recovery was 0.9056 vs the E01 record 0.9473 (gap 0.0417, beyond the 0.03 tolerance), caused by row-order sensitivity of the evaluation procedure; accepted by Echizen's decision on 2026-11-28. In G3-03 the 5 ns recovery check is treated as passed if the AUPRC checks pass and the recovery is within 0.01 of L2-24's measured 0.9056 (known deviation); the failure and the acceptance are both recorded in premise_checks. Any other premise failure stops the run.",
        "premise_checks": {},
        "by_horizon": {},
    }


def save_results(res):
    (OUT / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


def run_horizon(h_ns, X, S, Y, G, proteins, rank_cols, e01_ref):
    hi = HIDX[h_ns]
    t0 = time.time()
    y = Y[:, hi]
    pmap = {p: i for i, p in enumerate(proteins)}
    prot_of_row = np.array([pmap[g] for g in G])
    spans = []
    for i, p in enumerate(proteins):
        idx = np.where(prot_of_row == i)[0]
        spans.append((p, idx[0], idx[-1] + 1))
    print(f"=== horizon {h_ns} ns: n {len(y)} pos {int(y.sum())} ===", flush=True)

    rg, rc, rs = rank_cols
    v = S.mean(axis=1, keepdims=True).astype(np.float32)
    feats = {"static_only": X,
             "full_history": np.hstack([X, hist_stats(S, 3.5)]),
             "window_mean_1.0ns": np.hstack([X, v]),
             "rank_global": np.hstack([X, rg.reshape(-1, 1)]),
             "rank_compete": np.hstack([X, rc.reshape(-1, 1)]),
             "rank_shuffled": np.hstack([X, rs.reshape(-1, 1)])}

    preds, results, per_protein_ap = {}, {}, {}
    for cname in CONDITIONS:
        pred = oof_predict(feats[cname], y, G)
        preds[cname] = pred
        aps = macro_ap(y, pred, G, proteins)
        per_protein_ap[cname] = {p: aps.get(p) for p in proteins}
        results[cname] = dict(
            auprc=float(average_precision_score(y, pred)),
            macro_auprc=float(np.mean(list(aps.values()))),
            n_proteins_macro=len(aps),
            positives=int(y.sum()))
        print(cname, "pooled %.4f macro %.4f (%.0fs)"
              % (results[cname]["auprc"], results[cname]["macro_auprc"], time.time() - t0), flush=True)

    np.savez_compressed(
        OUT / f"oof_predictions_{h_ns}ns.npz",
        proteins=np.concatenate([np.full(e - s, p) for p, s, e in spans]),
        label=y.astype(np.int8),
        **{c: preds[c].astype(np.float32) for c in CONDITIONS})

    gain_pooled = results["full_history"]["auprc"] - results["static_only"]["auprc"]
    gain_macro = results["full_history"]["macro_auprc"] - results["static_only"]["macro_auprc"]

    def rec(cname, kind):
        if kind == "pooled":
            return (results[cname]["auprc"] - results["static_only"]["auprc"]) / gain_pooled
        return (results[cname]["macro_auprc"] - results["static_only"]["macro_auprc"]) / gain_macro

    ref = e01_ref[str(h_ns)]["A_true_1.0ns_mean"]
    checks = []

    def chk(name, got, reference, tol):
        ok = abs(got - reference) < tol
        checks.append(dict(check=name, got=float(got), reference=float(reference), tol=tol, ok=bool(ok)))
        print("check", name, "got %.4f ref %.4f tol %g -> %s" % (got, reference, tol, ok), flush=True)
        return ok

    ok_static = chk("static_pooled_vs_E01", results["static_only"]["auprc"], ref["ap_static"], 5e-3)
    ok_full = chk("full_pooled_vs_E01", results["full_history"]["auprc"], ref["ap_full"], 5e-3)
    rec_wm = rec("window_mean_1.0ns", "pooled")
    ok_rec = chk("window_mean_1.0_recovery_pooled_vs_E01", rec_wm, ref["recovery_pooled"], 0.03)
    ok = ok_static and ok_full and ok_rec

    if not ok and h_ns == 5 and ok_static and ok_full and not ok_rec:
        # 5 ns先の既知のずれ (L2-24 で実測 0.9056、E01 記録 0.9473)。
        # Echizen の判断で受け入れ済み。L2-24 の実測値の近くにある場合だけ通す。
        if abs(rec_wm - 0.9056) <= 0.01:
            checks.append(dict(
                check="premise_failure_accepted",
                basis="2026-11-28 Echizen の判断 (L2-24): 5 ns先の回復率のずれ "
                      "(0.9056 対 E01 0.9473) は行の順番への敏感さによる既知の"
                      "ずれとして受け入れ済み。G3-03 でも同じ扱いとする",
                got=float(rec_wm), l2_24_measured=0.9056, ok=True))
            ok = True
            print("premise: 5 ns recovery deviation matches the known L2-24 "
                  "deviation; accepted and recorded.", flush=True)

    res = load_results()
    res["premise_checks"][str(h_ns)] = checks
    save_results(res)
    if not ok:
        print("PREMISE FAILED at horizon", h_ns, "- stopping as instructed.", flush=True)
        sys.exit(2)
    print("premise OK for horizon", h_ns, flush=True)

    recovery = {c: dict(pooled=float(rec(c, "pooled")), macro=float(rec(c, "macro")))
                for c in GUIDE}
    ratio = {}
    for c in ("rank_global", "rank_compete", "rank_shuffled"):
        ratio[c] = dict(
            pooled=float(recovery[c]["pooled"] / recovery["window_mean_1.0ns"]["pooled"]),
            macro=float(recovery[c]["macro"] / recovery["window_mean_1.0ns"]["macro"]))

    per_protein = {}
    for p, s, e in spans:
        yy = y[s:e]
        entry = dict(n=int(e - s), positives=int(yy.sum()))
        ap_s = per_protein_ap["static_only"][p]
        ap_f = per_protein_ap["full_history"][p]
        entry["auprc_static"] = ap_s
        entry["auprc_full"] = ap_f
        entry["full_gain"] = (ap_f - ap_s) if (ap_s is not None and ap_f is not None) else None
        entry["auprc"] = {}
        entry["recovery"] = {}
        for c in GUIDE:
            ap = per_protein_ap[c][p]
            entry["auprc"][c] = ap
            if ap is not None and entry["full_gain"] is not None and entry["full_gain"] > 0:
                entry["recovery"][c] = float((ap - ap_s) / entry["full_gain"])
            else:
                entry["recovery"][c] = None
        per_protein[p] = entry

    # ---- ブートストラップ (タンパク質単位、L2-24 と同じ段取り) ----
    for cname in CONDITIONS:
        ap_np = ap_numpy(y, preds[cname].astype(np.float64))
        assert abs(ap_np - results[cname]["auprc"]) < 1e-9, (cname, ap_np, results[cname]["auprc"])
    print("numpy AP verified vs sklearn for all conditions", flush=True)

    boot_prep = {}
    for cname in CONDITIONS:
        score = preds[cname].astype(np.float64)
        order = np.argsort(-score, kind="stable")
        ss = score[order]
        starts = np.flatnonzero(np.r_[True, ss[:-1] != ss[1:]])
        boot_prep[cname] = dict(y_sorted=y[order].astype(np.float64),
                                prot_sorted=prot_of_row[order], starts=starts)

    def pooled_ap_boot(prep, mult):
        w = mult[prep["prot_sorted"]]
        wp = w * prep["y_sorted"]
        tp_g = np.add.reduceat(wp, prep["starts"])
        tot_g = np.add.reduceat(w, prep["starts"])
        cum_tp = np.cumsum(tp_g)
        cum_tot = np.cumsum(tot_g)
        precision = np.divide(cum_tp, cum_tot, out=np.zeros_like(cum_tp), where=cum_tot > 0)
        return float(np.sum((tp_g / cum_tp[-1]) * precision))

    defined = [p for p in proteins if per_protein_ap["static_only"][p] is not None]
    draw_to_defined = np.full(len(proteins), -1, dtype=int)
    for i, p in enumerate(proteins):
        if p in defined:
            draw_to_defined[i] = defined.index(p)
    ap_mat = np.array([[per_protein_ap[c][p] for c in CONDITIONS] for p in defined])
    cond_idx = {c: j for j, c in enumerate(CONDITIONS)}

    rng = np.random.default_rng(BOOT_SEED)
    nP = len(proteins)
    boot_rec = {kind: {c: [] for c in GUIDE} for kind in ("pooled", "macro")}
    n_bad_gain = dict(pooled=0, macro=0)
    for b in range(N_BOOT):
        draw = rng.integers(0, nP, nP)
        mult = np.bincount(draw, minlength=nP).astype(np.float64)
        ap_s = pooled_ap_boot(boot_prep["static_only"], mult)
        ap_f = pooled_ap_boot(boot_prep["full_history"], mult)
        g = ap_f - ap_s
        if g <= 0:
            n_bad_gain["pooled"] += 1
        else:
            for c in GUIDE:
                ap = pooled_ap_boot(boot_prep[c], mult)
                boot_rec["pooled"][c].append((ap - ap_s) / g)
        dpos = draw_to_defined[draw]
        wsel = dpos[dpos >= 0]
        if len(wsel) == 0:
            n_bad_gain["macro"] += 1
        else:
            m = ap_mat[wsel].mean(axis=0)
            gm = m[cond_idx["full_history"]] - m[cond_idx["static_only"]]
            if gm <= 0:
                n_bad_gain["macro"] += 1
            else:
                for c in GUIDE:
                    boot_rec["macro"][c].append(
                        (m[cond_idx[c]] - m[cond_idx["static_only"]]) / gm)
        if (b + 1) % 2000 == 0:
            print("bootstrap %d/%d (%.0fs)" % (b + 1, N_BOOT, time.time() - t0), flush=True)

    bootstrap = {}
    for kind in ("pooled", "macro"):
        bootstrap[kind] = {}
        for c in GUIDE:
            arr = np.array(boot_rec[kind][c])
            if len(arr) == 0 or np.isnan(arr).any():
                raise RuntimeError(f"bootstrap {kind} {c}: invalid values")
            bootstrap[kind][c] = dict(
                n_boot=int(len(arr)), seed=BOOT_SEED,
                point_estimate=recovery[c][kind],
                ci_lower=float(np.percentile(arr, 2.5)),
                ci_upper=float(np.percentile(arr, 97.5)),
                boot_mean=float(arr.mean()), boot_std=float(arr.std()))
    print("bootstrap done (%.0fs), bad gains: %s" % (time.time() - t0, n_bad_gain), flush=True)

    res = load_results()
    res["by_horizon"][str(h_ns)] = dict(
        horizon_ns=h_ns,
        metrics=results,
        base_gain=dict(pooled=float(gain_pooled), macro=float(gain_macro)),
        recovery_vs_full_history_gain=recovery,
        ratio_to_window_mean=ratio,
        bootstrap=dict(n_boot=N_BOOT, seed=BOOT_SEED, method="percentile",
                       resampling_unit="protein (100 test proteins, resampled with replacement)",
                       n_draws_with_nonpositive_gain=n_bad_gain,
                       results=bootstrap),
        per_protein=per_protein)
    save_results(res)
    print(f"horizon {h_ns} ns saved (%.0fs)" % (time.time() - t0), flush=True)
    print("recovery pooled:", {c: round(recovery[c]["pooled"], 4) for c in GUIDE}, flush=True)
    print("ratio pooled:", {c: round(ratio[c]["pooled"], 4) for c in ratio}, flush=True)
    return True


def write_csvs(res):
    lines = ["horizon_ns,condition,auprc_pooled,auprc_macro,recovery_pooled,recovery_macro,"
             "recovery_pooled_ci_lower,recovery_pooled_ci_upper,recovery_macro_ci_lower,recovery_macro_ci_upper,"
             "ratio_to_window_mean_pooled,ratio_to_window_mean_macro"]
    for h_ns in HORIZONS:
        hz = res["by_horizon"][str(h_ns)]
        for c in GUIDE:
            m = hz["metrics"][c]
            r = hz["recovery_vs_full_history_gain"][c]
            b = hz["bootstrap"]["results"]
            rat = hz["ratio_to_window_mean"].get(c, dict(pooled=1.0, macro=1.0))
            lines.append(",".join([
                str(h_ns), c,
                f"{m['auprc']:.6f}", f"{m['macro_auprc']:.6f}",
                f"{r['pooled']:.6f}", f"{r['macro']:.6f}",
                f"{b['pooled'][c]['ci_lower']:.6f}", f"{b['pooled'][c]['ci_upper']:.6f}",
                f"{b['macro'][c]['ci_lower']:.6f}", f"{b['macro'][c]['ci_upper']:.6f}",
                f"{rat['pooled']:.6f}", f"{rat['macro']:.6f}"]))
    (OUT / "results.csv").write_text("\n".join(lines) + "\n")

    plines = ["horizon_ns,protein,n,positives,auprc_static,auprc_full,full_gain,"
              + ",".join(f"auprc_{c}" for c in GUIDE) + ","
              + ",".join(f"recovery_{c}" for c in GUIDE)]
    for h_ns in HORIZONS:
        hz = res["by_horizon"][str(h_ns)]
        for p, entry in hz["per_protein"].items():
            row = [str(h_ns), p, str(entry["n"]), str(entry["positives"]),
                   "" if entry["auprc_static"] is None else f"{entry['auprc_static']:.6f}",
                   "" if entry["auprc_full"] is None else f"{entry['auprc_full']:.6f}",
                   "" if entry["full_gain"] is None else f"{entry['full_gain']:.6f}"]
            row += ["" if entry["auprc"][c] is None else f"{entry['auprc'][c]:.6f}" for c in GUIDE]
            row += ["" if entry["recovery"][c] is None else f"{entry['recovery'][c]:.6f}" for c in GUIDE]
            plines.append(",".join(row))
    (OUT / "per_protein.csv").write_text("\n".join(plines) + "\n")
    print("wrote results.csv / per_protein.csv", flush=True)


def main():
    h_ns = int(sys.argv[1])
    assert h_ns in HORIZONS, h_ns
    res = load_results()
    if str(h_ns) in res["by_horizon"]:
        print(f"horizon {h_ns} ns already done; skipping", flush=True)
        return
    X, S, Y, G, P, B, proteins = load_all()
    print("data loaded:", X.shape, S.shape, "blocks:", len(np.unique(B)), flush=True)
    t0 = time.time()
    v = S.mean(axis=1)
    rank_cols = compute_rank_columns(v, P, B)
    print("rank columns computed (%.0fs)" % (time.time() - t0), flush=True)
    e01 = json.loads(E01_RESULTS.read_text())
    e01_ref = e01["protocol_a_and_c"][MODE]["by_horizon"]
    assert e01["protocol_a_and_c"][MODE]["n_candidates"] == N_EXPECTED
    run_horizon(h_ns, X, S, Y, G, proteins, rank_cols, e01_ref)
    res = load_results()
    if all(str(h) in res["by_horizon"] for h in HORIZONS):
        write_csvs(res)
        print("ALL HORIZONS DONE", flush=True)


if __name__ == "__main__":
    main()
