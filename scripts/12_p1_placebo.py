"""Post-hoc placebo splits for the opening-sequence tests of P1 (added 2026-12-12).

Why: the exact year-label permutation test of P1 is valid for the null "the yearly statistics are
exchangeable". Slow drift or year-to-year autocorrelation breaks that null without any AI effect, so
p = 0.0003 alone does not separate an AI change from ordinary drift. The P4 placebo (45_p4_placebo.py)
checks this for the AUC only. This script applies the same idea to the conditional entropy
H(X_k | S_{k-1}), the joint entropy H(S_k) and the JS divergence of the k-move opening distribution.

Data: yearly subsamples of N_lt games for 1990..T, where N_lt = floor(0.8 * smallest yearly count over
1990..T) is the long-term N of 10_p1_entropy.py. The entropies come from the same cached profiles as
fig_p1_longterm (B = 100). k <= 5; at this N, k = 5 is borderline (largest m_5 / N is about 0.51).

Design 1 ("main spec"): the main P1 split moved along the years. Window s: pre = s..s+5, gap s+6..s+7,
post = s+8..s+15. s = 2010 is the AI contrast (2010-15 vs 2018-25, as in P1 but at N_lt). Placebos:
windows whose years all lie before the transition (post block <= 2015): s = 1990..2000, 11 windows.
The other windows contain 2016-2017 and are computed but not used. In each window the P1 test is
repeated: entropies, exact two-sided test of the mean difference of yearly values over the
C(14, 6) = 3,003 relabelings; JS, pooled JS recomputed under every relabeling (one-sided), median over
B_JS subsamples.
  Calibration: the share of placebo windows with p <= 0.05 estimates how often the test, as used,
  rejects with no AI boundary inside the window (windows overlap, so the 11 are not independent).
  Size: |delta_AI| against the largest placebo |delta|. With 11 placebos the rank cannot reach 0.05.

Design 2 ("block spec"): the design of the P4 placebo. Block A = b-5..b-3, block B = b..b+2,
b = 1995..2023; b = 2018 is the AI contrast (2013-15 vs 2018-20). Clean placebos: b = 1995..2013 and
b = 2023 (2018-20 vs 2023-25, inside the post-AI period): 20 contrasts. Statistic: entropies,
delta = mean(B) - mean(A) of yearly values; JS, excess JS = JS(pooled A, pooled B) minus its mean over
the C(6, 3) = 20 relabelings of the six years (median over B_JS subsamples). The AI contrast is larger
than ordinary drift if it exceeds all 20 placebos (rank p = 1/21), as in P4. Entropies compare |delta|
(a change in either direction counts as drift); JS compares the signed excess.

Outputs
  <tables>/table_p1_placebo_windows.csv   design 1: window x measure x k
  <tables>/table_p1_placebo_blocks.csv    design 2: boundary x measure x k
  <tables>/table_p1_placebo_test.csv      AI contrast against its placebos, per design x measure x k
  <figures>/fig_p1_placebo_timeline       design 2 by boundary year b
  <results>/p1_placebo.json
"""
from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.config import cli, rng_for, write_json
from goera.entropy import yearly_profiles
from goera.sample import choose_n_per_year, last_complete_year
from goera.stats import year_perm_p

K_TEST = 5
B_JS = 20
FIRST = 1990
MEASURES = ("cond", "joint", "js")
YLABEL = {"cond": "Δ H(X_k | S_{k-1})  [bits]", "joint": "Δ H(S_k)  [bits]", "js": "excess JS  [bits]"}


def js_bits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise JS divergence (bits) between count rows a and b (same columns)."""
    pa = a / a.sum(-1, keepdims=True)
    pb = b / b.sum(-1, keepdims=True)
    m = (pa + pb) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = np.where(pa > 0, pa * np.log2(pa / m), 0.0)
        tb = np.where(pb > 0, pb * np.log2(pb / m), 0.0)
    return 0.5 * ta.sum(-1) + 0.5 * tb.sum(-1)


def load_or_compute(path, fn, force: bool):
    if path.exists() and not force:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    res = fn()
    np.savez_compressed(path, **res)
    return res


def indicator(n: int, r: int) -> np.ndarray:
    """Rows: all r-subsets of range(n) as 0/1 vectors. Row 0 is (0, ..., r-1), the observed labeling."""
    combos = np.array(list(itertools.combinations(range(n), r)))
    I = np.zeros((len(combos), n))
    I[np.arange(len(combos))[:, None], combos] = 1.0
    return I


def js_relabelings(sub: np.ndarray, I: np.ndarray, chunk: int = 500) -> np.ndarray:
    """Pooled JS between the 'first-block' and 'second-block' years for every labeling in I.
    sub: (n_years, n_types) counts of the window's years, in window order."""
    tot = sub.sum(0, keepdims=True)
    out = np.empty(len(I))
    for i in range(0, len(I), chunk):
        a = I[i: i + chunk] @ sub
        out[i: i + chunk] = js_bits(a, tot - a)
    return out


def role_of(first_block: list[int], second_block: list[int], is_ai: bool, transition: list[int]) -> str:
    if is_ai:
        return "ai"
    years = first_block + second_block
    if max(years) < transition[0] or min(years) > transition[1]:
        return "placebo"
    return "excluded"


def main() -> None:
    cfg, _ = cli(__doc__)
    P, eras, smp = cfg.paths, cfg["eras"], cfg["sampling"]
    t0 = time.time()
    K, B = cfg["p1"]["k_max"], smp["B"]
    transition = list(eras["transition"])

    pref = pd.read_parquet(P.processed / "prefixes.parquet")
    ids = pref[[f"p{k:02d}" for k in range(1, K + 1)]].to_numpy()
    years = pref["year"].to_numpy().astype(int)
    counts = pd.Series(years).value_counts().sort_index()
    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    lt_years = list(range(eras["long_term"][0], T + 1))
    N_lt, y_lt = choose_n_per_year(counts, lt_years, smp["n_cap"], smp["n_frac"])
    print(f"T={T}  N_lt={N_lt} (bottleneck {y_lt})  years {lt_years[0]}-{lt_years[-1]}")

    # ---- yearly entropies: the cached long-term profiles of 10_p1_entropy.py ----------------------
    K_lt = min(8, K)
    lt = load_or_compute(P.interim / f"p1_Hlt_N{N_lt}_B{B}.npz",
                         lambda: yearly_profiles(ids[:, :K_lt], years, lt_years, N_lt, B, cfg.seed, tag="p1lt"),
                         cfg.force)
    Ylt = [int(y) for y in lt["years"]]
    row = {y: i for i, y in enumerate(Ylt)}
    H = {"cond": lt["H_cond"].mean(1), "joint": lt["H_mm"].mean(1)}  # (Y, K_lt + 1)
    ratio = lt["m"].mean(1) / N_lt  # m_k / N per year

    # ---- designs ------------------------------------------------------------------------------
    ai_s, ai_b = eras["pre"][0], eras["post_start"]
    assert list(range(ai_s + 8, ai_s + 16)) == list(range(ai_b, T + 1)), "main split is not 6 | 2 | 8"
    d1 = []
    for s in range(FIRST, T - 15 + 1):
        A, Bk = list(range(s, s + 6)), list(range(s + 8, s + 16))
        d1.append(dict(design="main_spec", key=s, A=A, B=Bk, role=role_of(A, Bk, s == ai_s, transition)))
    d2 = []
    for b in range(FIRST + 5, T - 2 + 1):
        A, Bk = list(range(b - 5, b - 2)), list(range(b, b + 3))
        d2.append(dict(design="block_spec", key=b, A=A, B=Bk, role=role_of(A, Bk, b == ai_b, transition)))
    I14, I6 = indicator(14, 6), indicator(6, 3)
    for w in d1 + d2:
        w["rows"] = [row[y] for y in w["A"] + w["B"]]

    # ---- entropies ----------------------------------------------------------------------------
    recs = []
    ks = np.arange(1, K_TEST + 1)
    for w in d1 + d2:
        a_rows, b_rows = [row[y] for y in w["A"]], [row[y] for y in w["B"]]
        mmax = ratio[w["rows"]][:, ks].max(0)
        for meas in ("cond", "joint"):
            Xa, Xb = H[meas][a_rows][:, ks], H[meas][b_rows][:, ks]
            delta = Xb.mean(0) - Xa.mean(0)
            p = year_perm_p(Xa, Xb) if w["design"] == "main_spec" else np.full(K_TEST, np.nan)
            for j, k in enumerate(ks):
                if meas == "joint" and k == 1:
                    continue  # H(S_1) = H(X_1 | S_0)
                recs.append(dict(design=w["design"], key=w["key"], role=w["role"], A=f"{w['A'][0]}-{w['A'][-1]}",
                                 B=f"{w['B'][0]}-{w['B'][-1]}", measure=meas, k=int(k), stat=delta[j], p=p[j],
                                 p_max=p[j], max_m_over_N=mmax[j]))
    print(f"entropies done ({time.time() - t0:.0f}s)", flush=True)

    # ---- JS: one subsample of N_lt games per year, B_JS times -----------------------------------
    idx = {y: np.flatnonzero(years == y) for y in Ylt}
    js = []
    for draw in range(B_JS):
        rng = rng_for(cfg.seed, "p1placebo", "js", N_lt, draw)
        samp = np.concatenate([rng.choice(idx[y], size=N_lt, replace=False) for y in Ylt])
        yr = np.repeat(np.arange(len(Ylt)), N_lt)
        for k in ks:
            u, inv = np.unique(ids[samp, k - 1], return_inverse=True)
            Cnt = np.zeros((len(Ylt), u.size))
            np.add.at(Cnt, (yr, inv), 1.0)
            for w in d1 + d2:
                sub = Cnt[w["rows"]]
                sub = sub[:, sub.sum(0) > 0]
                Tall = js_relabelings(sub, I14 if w["design"] == "main_spec" else I6)
                js.append(dict(design=w["design"], key=w["key"], draw=draw, k=int(k), js_obs=Tall[0],
                               excess=Tall[0] - Tall.mean(), p=(Tall >= Tall[0] - 1e-12).mean()))
        print(f"  JS draw {draw + 1}/{B_JS} ({time.time() - t0:.0f}s)", flush=True)
    js = pd.DataFrame(js)
    agg = js.groupby(["design", "key", "k"]).agg(js_obs=("js_obs", "median"), stat=("excess", "median"),
                                                  p=("p", "median"), p_max=("p", "max")).reset_index()
    meta = {(w["design"], w["key"]): w for w in d1 + d2}
    for r in agg.itertuples():
        w = meta[(r.design, r.key)]
        recs.append(dict(design=r.design, key=r.key, role=w["role"], A=f"{w['A'][0]}-{w['A'][-1]}",
                         B=f"{w['B'][0]}-{w['B'][-1]}", measure="js", k=int(r.k), stat=r.stat,
                         p=r.p if r.design == "main_spec" else np.nan,
                         p_max=r.p_max if r.design == "main_spec" else np.nan,
                         max_m_over_N=ratio[w["rows"]][:, r.k].max(), js_obs=r.js_obs))
    tab = pd.DataFrame(recs)
    tab["reliable"] = tab.max_m_over_N <= cfg["p1"]["reliability_c"]
    t1 = tab[tab.design == "main_spec"].rename(columns={"key": "s"})
    t2 = tab[tab.design == "block_spec"].rename(columns={"key": "b"}).drop(columns=["p", "p_max"])
    t1.to_csv(P.tables / "table_p1_placebo_windows.csv", index=False)
    t2.to_csv(P.tables / "table_p1_placebo_blocks.csv", index=False)

    # ---- AI contrast against its placebos -----------------------------------------------------
    tests = []
    for design, t in (("main_spec", tab[tab.design == "main_spec"]), ("block_spec", tab[tab.design == "block_spec"])):
        for (meas, k), g in t.groupby(["measure", "k"]):
            ai = g[g.role == "ai"].iloc[0]
            plc = g[g.role == "placebo"]
            if meas == "js":  # divergence: signed excess, larger = more different
                size_ai, size_pl = ai.stat, plc.stat.to_numpy()
            else:
                size_ai, size_pl = abs(ai.stat), plc.stat.abs().to_numpy()
            n_ge = int((size_pl >= size_ai).sum())
            same_dir = int(((np.sign(plc.stat) == np.sign(ai.stat)) & (size_pl >= size_ai)).sum())
            rec = dict(design=design, measure=meas, k=int(k), ai_stat=ai.stat, n_placebo=len(plc),
                       placebo_max=size_pl.max(), n_placebo_ge_ai=n_ge, n_placebo_ge_ai_same_dir=same_dir,
                       rank_p=(1 + n_ge) / (1 + len(plc)), excess_over_max=size_ai - size_pl.max(),
                       beats_all=n_ge == 0, reliable=bool(g.reliable.all()))
            if design == "main_spec":
                rec.update(ai_p=ai.p, n_placebo_p05=int((plc.p <= 0.05).sum()), placebo_min_p=plc.p.min())
            else:
                post_int = plc[plc.key > ai_b]
                rec.update(post_internal_stat=post_int.stat.iloc[0] if len(post_int) else np.nan)
            tests.append(rec)
    tests = pd.DataFrame(tests)
    tests.to_csv(P.tables / "table_p1_placebo_test.csv", index=False)

    # ---- figure: design 2 by boundary year ----------------------------------------------------
    pl.setup()
    kcols = [2, 3, 4, 5]
    fig, axes = pl.plt.subplots(3, len(kcols), figsize=(7.6, 6.2), sharex=True)
    for i, meas in enumerate(MEASURES):
        for j, k in enumerate(kcols):
            ax = axes[i, j]
            g = t2[(t2.measure == meas) & (t2.k == k)].sort_values("b")
            ex = g[g.role == "excluded"]
            ax.axvspan(ex.b.min() - 0.5, ex.b.max() + 0.5, color=pl.AQUA, alpha=0.08, lw=0, zorder=0)
            ax.axhline(0, color=pl.AXIS, lw=0.8, zorder=1)
            ax.plot(g.b, g.stat, color=pl.AXIS, lw=0.8, zorder=2)
            plc = g[g.role == "placebo"]
            ax.scatter(plc.b, plc.stat, s=12, color=pl.INK2, lw=0, zorder=3, label="Placebo contrast")
            ax.scatter(ex.b, ex.stat, s=12, facecolors="white", edgecolors=pl.AXIS, lw=0.8, zorder=3,
                       label="Contains 2016–17 (not used)")
            ai = g[g.role == "ai"]
            ax.scatter(ai.b, ai.stat, s=34, color=pl.INK, zorder=4, label="AI contrast (b = 2018)")
            r = tests[(tests.design == "block_spec") & (tests.measure == meas) & (tests.k == k)].iloc[0]
            lim = r.placebo_max
            if meas == "js":
                ax.axhline(lim, color=pl.INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
            else:
                for v in (lim, -lim):
                    ax.axhline(v, color=pl.INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
            unrel = "" if r.reliable else " *"
            ax.set_title(f"k = {k}{unrel}", loc="left", fontsize=8.5)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(YLABEL[meas], fontsize=7.5)
            if i == 2:
                ax.set_xlabel("Boundary year b", fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pl.save(fig, "fig_p1_placebo_timeline", P.figures)

    # ---- JSON + console summary -----------------------------------------------------------------
    write_json({"N_lt": N_lt, "T": T, "B_entropy": B, "B_js": B_JS, "k_test": K_TEST,
                "max_m_over_N_by_k": {int(k): float(ratio[:, k].max()) for k in ks},
                "tests": tests.to_dict(orient="records"), "seconds": round(time.time() - t0, 1)},
               P.results / "p1_placebo.json")
    pd.set_option("display.width", 200)
    for design in ("main_spec", "block_spec"):
        cols = ["measure", "k", "ai_stat", "placebo_max", "n_placebo_ge_ai", "n_placebo_ge_ai_same_dir", "rank_p",
                "excess_over_max", "reliable"]
        cols += ["ai_p", "n_placebo_p05", "placebo_min_p"] if design == "main_spec" else ["post_internal_stat"]
        print(f"\n== {design} ==")
        print(tests[tests.design == design][cols].round(4).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
