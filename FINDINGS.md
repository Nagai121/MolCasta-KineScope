# KineScope findings — free to take

This repository summarizes an empirical study of **what a short molecular dynamics (MD) trajectory tells a predictor about future local protein events (1–90 ns ahead)**, why static structural features fail to capture that signal, and how far lightweight implicit-solvent physics and generative MD models can recover it.

All findings and result files are released under **CC0** (code under **MIT**): use them for any purpose, with no obligation to collaborate, cite, or reply.

---

## The question

Take a single protein snapshot and a pair of donor/acceptor atoms that are currently close (3.5–6.0 Å) but not yet hydrogen-bonded. Now try to predict whether that pair will form a hydrogen bond (or break an existing one, or form a contact or salt bridge) **1 to 90 ns later**.

Adding just **1 ns of explicit-solvent MD history** substantially improves prediction accuracy all the way out to 90 ns—even on unseen proteins and even on top of a 20-feature static structural baseline (for example, +0.094 AUPRC at 1 ns and +0.054 at 90 ns for hydrogen-bond formation; +0.215 at 1 ns and +0.144 at 90 ns for contacts, measured via 5-fold protein-grouped cross-validation across 100 unseen proteins × 3 replicas from the ATLAS database, 484,049 candidate pairs).

**Why does a 1 ns trajectory help predict what happens 90 ns later, and can we obtain that signal without running explicit-solvent MD?**

---

## Four main findings

### 1. Almost all of the 90 ns predictive gain comes from one number: the pair's local equilibrium distance

For hydrogen-bond formation and dissociation, the pair's **mean distance over the 1 ns window alone** recovers **90–96%** of the full 6-statistic trajectory gain across all horizons (1–90 ns). Fluctuation amplitude, minimum distance, and short-term trend add very little.

Why does a 1 ns mean stay informative 90 ns later? Not because 1 ns of motion encodes long-term trajectory memory, but because a single static snapshot contains local thermal and packing distortion. Short relaxation moves the pair toward the center of its local metastable basin—an equilibrium offset that persists across halves of the window (`r = 0.58–0.67`) and across independent MD replicas starting from the same structure (`r = 0.39` for H-bond formation, `0.57` for H-bond dissociation, `0.42` for salt bridges). Across 100 unseen proteins, the residual error left by static features (`0.56 Å` for H-bond formation) is **2.8× larger** than the single-replica thermal noise floor (`0.20 Å`).

### 2. Static local physics features cannot predict this offset

We systematically tested six physical feature families computed from the static starting structure across the same 100 unseen proteins:

- sidechain dihedral angles (χ)
- backbone dihedral angles (φ, ψ)
- local electrostatic field at the pair midpoint
- surrounding hydrogen-bond network and competing partners (including water)
- bridging water molecules between the pair
- full atomistic electrostatic and van der Waals interaction energies (CHARMM36m)

None of them explains the offset individually, and **combining all of them simultaneously explains only 9–12% of the residual variance** (reducing residual SD from `0.60 Å` to `0.56–0.57 Å`, far above the `0.20 Å` noise floor). The residuals also show almost no spatial clustering across nearby pairs unless they share a residue (`r = 0.10` for shared-residue pairs; `0.02` for nearby non-shared pairs). In short, the offset appears to be a genuine many-body relaxation property rather than a local static descriptor.

### 3. Water-free implicit-solvent relaxation (4 × 100 ps, ~55 s/protein) breaks the static wall

Starting strictly from the same single static frame—with **no explicit water molecules**—we ran four short (100 ps) implicit-solvent MD relaxations per protein (GBn2 continuum solvent with the AMBER14 force field, averaging ~55 seconds per protein on a consumer RTX 4060 Ti GPU across 25 unseen proteins, 13,687 pairs).

This lightweight relaxation breaks through the barrier where all six static feature families failed:

- Its pair-mean offset correlates with the true explicit-solvent residual at **`r = 0.52`**, cutting the prediction residual from `0.60 Å` down to `0.51 Å`.
- Using **only the single mean distance** from implicit-solvent MD recovers **55–86%** of explicit 1 ns MD's downstream H-bond prediction gain across every horizon from 1 ns to 90 ns.
- Using all summary statistics reaches **67–69% at 10–50 ns** and **116% at 90 ns** (averaging four short trajectories suppresses single-replica thermal noise).

Explicit water molecules are therefore *not* required to capture most of the local equilibrium offset: fast many-body steric and electrostatic relaxation in a continuum solvent already recovers the majority of the signal at roughly 1/10–1/15 the wall-clock cost of explicit 1 ns MD.

### 4. Paired 6-phenomena comparison (49 held-out proteins): implicit physics vs. MDGen vs. hybrid

Because 88 of our initial 100 proteins appear in MDGen's training set, we ran a **strictly paired replication across all 49 held-out proteins with length ≤ 250 residues** (`L = 38–240`, zero training overlap, 117,803 total candidate pairs) from MDGen's official test split, measuring **all six local molecular phenomena simultaneously** from the exact same single starting frame (OpenMM GBn2 `4 × 100 ps` at ~70 s/protein; MDGen 100 ns rollout at ~52 s/protein; identical 5-fold protein CV splits + 2,000 protein-cluster bootstraps).

| Phenomenon (`N` pairs, 49 proteins) | Residual `r` vs. explicit MD: GBn2 / MDGen | GBn2 recovery (1–90 ns) | MDGen 100 ns recovery (1–90 ns) | **Hybrid (`GBn2 + MDGen`) recovery** | Key paired result (95% bootstrap CI) |
|---|---:|---:|---:|---:|---|
| **H-bond formation** (32,758) | **+0.49** / +0.23 | **61–111%** | 24–51% | **72–115%** | GBn2 > MDGen on 5/6 horizons; Hybrid > GBn2 on 4/6 |
| **H-bond dissociation** (14,764) | **+0.36** / +0.19 | **59–141%** | 9–94% | **56–161%** | GBn2 > MDGen on 5/6; Hybrid > GBn2 on 4/6 (**150–161%** at 30–90 ns) |
| **Contact formation** (48,686) | **+0.54** / +0.24 | **71–98%** | 13–25% | **75–100%** | GBn2 > MDGen on **6/6** horizons (+0.10 to +0.13 AUPRC) |
| **Contact dissociation** (20,543) | **+0.51** / +0.23 | **90–109%** | 16–45% | **90–120%** | GBn2 > MDGen on **6/6**; Hybrid > GBn2 at 50–90 ns |
| **Salt-bridge formation** (807) | **+0.51** / +0.25 | variable (small `N`) | beats GBn2 at 90 ns | rescued | MDGen > GBn2 at 90 ns (−0.086 AUPRC*); Hybrid > GBn2 on 3/6 |
| **Salt-bridge dissociation** (245) | +0.26 / **+0.33** (short **+0.40**) | 23–119% | beats GBn2 at 10–50 ns | rescued | **Only phenomenon where MDGen beats GBn2 on residual `r`**; Hybrid > GBn2 on 3/6 (+0.07 to +0.10 AUPRC*) |

Three physical findings stand out from this paired benchmark:

- **Universality across H-bonds and contacts:** Water-free continuum relaxation is even stronger on residue contacts (71–109% recovery across 1–90 ns) than on H-bonds, outperforming MDGen on **22 of 24** horizon × phenomenon cells across these four phenomena (95% CI > 0).
- **Interaction-type separation (salt-bridge stress test):** Salt-bridge dissociation is the *only* phenomenon where MDGen outperforms GBn2 on explicit-solvent residual alignment (`+0.40/+0.33` vs. `+0.26`) and 10–50 ns prediction—matching the classical over-stabilization of exposed salt bridges in continuum GBn2 versus MDGen's explicit-solvent CHARMM36m training.
- **Complementary physics + generative hybrid:** Because GBn2 and MDGen residuals correlate only weakly with each other (`r = 0.19–0.26`), combining them produces statistically significant paired AUPRC gains over GBn2 alone across H-bonds (8/12 cells, reaching 150–161% of single-replica explicit 1 ns MD on H-bond dissociation at 30–90 ns), long-horizon contact dissociation (50–90 ns), and salt bridges (5/12 cells, +0.05 to +0.10 AUPRC).

---

## Short explicit-solvent MD: true scaling and GPU cost

When running explicit-solvent MD directly (without any time gap between the history window and the prediction origin):

- **Initial relaxation vs. steady state:** A 0.1 ns window immediately following the starting structure (`0.0 → 0.1 ns`) recovers **48–60%** of the 1 ns gain (58% at 90 ns), whereas a steady-state 0.1 ns window (`0.9 → 1.0 ns`) recovers only **36–44%** for H-bond formation and **28–45%** for H-bond dissociation.
- **Practical window length:** In steady state, **0.2–0.5 ns** is the reliable sweet spot (`0.5 ns` recovers **75–88%** across horizons).
- **Real GPU cost:** On an RTX 4060 Ti running explicit AMBER14 + TIP3P (`123–188 ns/day`) with standard 200 ps equilibration, fixed preparation and equilibration account for **66–69%** of a 0.1 ns run. The true `0.1 ns / 1.0 ns` wall-clock cost ratio is **0.27–0.28 (~1/3.6)**—e.g., 3.8 min vs. 14.2 min for a 206-residue protein (`1mix_A`).

---

## Rank-only guidance: most of the gain survives discarding absolute distances (G3-01)

What carries the guidance: the absolute value of a pair's mean distance, or its relative position among the other candidate pairs? Using the E01 public base (static20, H-bond formation, horizons 1–90 ns), the guidance value (mean pair distance over frames 0–10, recovery 0.91–0.95) was replaced by rank-only quantities, with the decision rule fixed in advance (ratio to the absolute-value condition ≥ 0.8 = largely preserved; ≤ 0.5 = strong form rejected). Premise checks against the E01 records passed at all horizons, and a shuffled-rank control recovered ≈ 0 (−0.03 to −0.00), so no leakage is indicated.

- **Rank within the whole candidate set of a protein (per replica block):** recovery 0.73–0.82, ratio to the absolute-value condition **0.80–0.87** (pooled; 0.88–0.94 for per-protein means). Discarding absolute distances entirely and keeping only the ordering retains about four fifths of the guidance.
- **Rank restricted to pairs sharing a residue (the competing set, median size 8):** recovery 0.20–0.28, ratio **0.22–0.29** at every horizon. The ordering inside the competing set alone does not carry most of the guidance.

So the carrier is relative ordering, but at the scale of the protein's whole candidate set, not only within residue-sharing competitors. One recorded caveat: the restricted rank discards every relation to pairs outside the competing set, so part of its loss may come from that removal rather than from competition being irrelevant.

## The deviation from the starting distance carries almost nothing (G3-04)

G3-04 replaced the guidance value with the pair's deviation from its frame-0 distance (offset = mean distance − frame-0 distance), as a value and as a whole-set rank, on the same base. Premise checks passed at all horizons and the shuffled control recovered ≈ 0. The offset value's ratio to the absolute-value condition was 0.021–0.061 pooled, and the offset rank's ratio was 0.016–0.054 — at every horizon, essentially nothing. The carrier is therefore not how much a pair moved from where it started, but the ordering of the mean distances themselves: where the pair ends up relative to the others, not the size or direction of its displacement.

## The rank must stay fine-grained (G3-05)

G3-05 coarsened the whole-set rank on the same base: 10 equal-frequency bins, 5 bins, 2 bins, and a flag for the closest 10% only. Premise checks passed at all horizons. Ratios to the absolute-value condition (pooled): 10 bins 0.417–0.525, 5 bins 0.134–0.197, 2 bins 0.021–0.047, closest-10% flag 0.367–0.445. Both lines fixed in advance were missed (10 bins ≥ 0.8; closest-10% ≥ 0.5), and the loss is monotone in coarseness. What G3-01 identified as the carrier is the fine-grained ordering itself, not a coarse position such as being in the closest group.

## Adding the competing-set rank does not close the gap (G3-02)

G3-02 fed both ranks together (whole-set rank + competing-set rank) on the same base. Premise checks passed at all horizons, and the shuffled control recovered ≈ 0 (−0.03 to −0.00). The ratio to the absolute-value condition was 0.805–0.866 pooled — below the 0.95 line fixed in advance at every horizon, so the gap left by discarding absolute values is not closed by adding the competing-set rank. The difference between the two-rank condition and the whole-set rank alone was −0.009 to +0.011, within the 0.03 line fixed in advance, with no consistent sign. So the low value of the competing-set rank alone in G3-01 is not because competition information works only in combination: the competing-set rank carries almost no information beyond the whole-set rank.

## Dissociation shows the same rank-only preservation (G3-03)

G3-03 repeated G3-01 for hydrogen-bond dissociation, on the same base as L2-24. The whole-set rank's ratio to the absolute-value condition was 0.860–0.932 pooled across the six horizons, so dissociation preserves the same ~80–90% by rank alone as formation does. The competing-set rank was lower than for formation (0.119–0.234), and the shuffled control's ratio to the absolute-value condition was ≈ 0 (0.020 at 90 ns; the largest value was 0.032 at 50 ns). Two premise-check exceedances were accepted by Echizen and are recorded in the experiment: at 5 ns the window-mean recovery was 0.8991 against the E01 record 0.9473 (gap 0.048; the acceptance was first recorded on the coordinator's instruction by analogy to L2-24, and Echizen himself confirmed it on 2026-11-30), and at 90 ns it was 0.9187 against 0.9504 (gap 0.0317 against a 0.03 tolerance; accepted by Echizen on 2026-11-30 and aggregated from the saved predictions without re-fitting).

---

## Open directions

If you want to build on these findings, two concrete directions stand out:

1. **Direct equilibrium-offset prediction from 3D structure:** Because 90–96% of the downstream gain compresses into one reproducible scalar per pair (with 2.8× signal-to-noise across replicas), training a 3D equivariant model directly to predict the sub-ns equilibrium distance offset—instead of generating full trajectories—may be a much cleaner target.
2. **Short implicit physics + generative MD hybrids:** Combining ~55 s of continuum-solvent relaxation (strong at 0–1 ns) with a ~40 s generative rollout (strong at 5–90 ns) is a natural next benchmark.

---

## Revision note (what changed from earlier versions of this repository)

Earlier internal experiments in this repository (preserved in `experiments/` for transparency) used a proprietary base predictor, a CPU-only 20 ps equilibration benchmark, internal prototype generators, and a history window (`[0, 1]`) separated by a 1.0 ns gap from the origin frame (`10`). When re-tested under 100% public, leak-free conditions (`experiments/E01`–`E04`), three earlier claims were revised or retired:

- **"0.1 ns steady-state MD recovers ≥50% at all horizons"** → retired (inflated by the 1.0 ns time gap; true steady-state 0.1 ns is 36–44%, while initial `0.0 → 0.1 ns` relaxation is 48–60%).
- **"0.1 ns explicit MD costs ~1/8 of 1.0 ns"** → revised (true GPU cost with 200 ps equilibration is ~1/3.6, ratio `0.27–0.28`).
- **"Generative MD models suffer ~97% static redundancy and zero guidance"** → retired as a general claim (true of our internal prototype generators, not of published `MDGen`, which shows static R² = `0.49` and 55–78% recovery at 5–90 ns).

---

## Data and license

- Underlying trajectories come from **ATLAS**: Vander Meersche, Y. et al. (2024) *Nucleic Acids Research* 52(D1), D384–D392, doi:10.1093/nar/gkad1084 (CC BY-NC 4.0). Trajectories are not redistributed here; derived quantities inherit ATLAS's non-commercial condition. Please cite ATLAS if using the data side.
- Findings, text, and result files in this repository: **CC0**.
- Code in this repository: **MIT**.

## Experiment index

| Series | What it contains | Link |
|---|---|---|
| Public verification (short explicit MD & GPU cost) | 100-protein zero-gap scaling (4 phenomena) + RTX 4060 Ti explicit-solvent timings | [experiments/E01_true_short_md_guidance](experiments/E01_true_short_md_guidance/README.md) |
| Public verification (static wall & replica floor) | 100-protein replica noise floor + simultaneous 5-family static elimination (no proprietary features) | [experiments/E02_public_k3_and_replica_floor](experiments/E02_public_k3_and_replica_floor/README.md) |
| Public verification (implicit-solvent relaxation) | 4 × 100 ps OpenMM GBn2 relaxation vs static features & explicit 1 ns MD (25 unseen proteins) | [experiments/E03_implicit_md_relaxation_vs_k3](experiments/E03_implicit_md_relaxation_vs_k3/README.md) |
| Public verification (generative MD diagnostic) | MDGen evaluated on 25 strictly held-out test proteins | [experiments/E04_public_generator_static_redundancy](experiments/E04_public_generator_static_redundancy/README.md) |
| **Paired 6-phenomena replication (49 proteins)** | **Strictly paired GBn2 vs. MDGen vs. Hybrid across all 6 phenomena (117,803 pairs, 2,000 protein bootstraps)** | [experiments/E05_paired_6phenomena_replication](experiments/E05_paired_6phenomena_replication/README.md) |
| Static-physics elimination & spatial clustering | Individual physical feature tests (χ, H-bond network, E-field, φ/ψ, bridging water, CHARMM36m energy, combined, clustering) | `experiments/K3-01_*` – `K3-08_*` |
| Rank-only guidance (G3) | Guidance value replaced by rank-only quantities on the E01 public base: whole-set rank preserves ~80% for both formation and dissociation, competing-set rank ~25% or less | [experiments/G3-01_hb_formation_rank_only_e01_public_base](experiments/G3-01_hb_formation_rank_only_e01_public_base/README.md), [experiments/G3-03_hb_dissociation_rank_only_e01_public_base](experiments/G3-03_hb_dissociation_rank_only_e01_public_base/README.md) |
| Literature review & novelty audit | Prior work in biophysics, MD datasets, and generative MD | [docs/literature/README.md](docs/literature/README.md) |
