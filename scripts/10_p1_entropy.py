"""P1: diversity by depth - conditional entropy H_t(k) and JS divergence (H1).

Outputs
  <tables>/table_p1.csv           year x k: H mean & subsample band, reliability, JS, floor
  <tables>/table_p1_era.csv       contrast x metric (H, JS, H_joint) x k: era means, delta, 95% year-bootstrap CI,
                                  exact permutation p
  <tables>/table_p1_longterm.csv  1990-T at a common smaller N (context only)
  <tables>/table_p1_signatures*.csv  yearly signature shares, era contrasts, 3-year block placebo (post hoc)
  <figures>/fig_p1_entropy_heatmap, fig_p1_js_heatmap, fig_p1_entropy_lines, fig_p1_longterm
  <results>/p1.json

--signatures-only redraws fig_p1_signatures and rebuilds the placebo table from the signature tables.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm

from goera import plotting as pl
from goera.config import cli, rng_for, write_json
from goera.entropy import js_profiles, yearly_profiles
from goera.sample import choose_n_per_year, last_complete_year
from goera.stats import n_relabelings, year_boot_diff, year_perm_p


def contiguous_years(counts: pd.Series, T: int, start: int, N: int) -> list[int]:
    out = []
    for y in range(T, start - 1, -1):
        if counts.get(y, 0) >= N:
            out.insert(0, y)
        else:
            break
    return out


def load_or_compute(path, fn, force: bool):
    if path.exists() and not force:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    res = fn()
    np.savez_compressed(path, **res)
    return res


def era_ci(X: np.ndarray, rng, n_boot: int):
    """Bootstrap-over-years CI of an era mean. X: (n_years, K+1)."""
    idx = rng.integers(0, len(X), size=(n_boot, len(X)))
    b = X[idx].mean(1)
    return X.mean(0), np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)


SIG_LABELS = {
    "white_diagonal": "White's first move in the\ndiagonal corner",
    "early_33": "Direct 3-3 invasion under a\nhoshi within the first 20 moves",
    "first_33": "Black's first move\non a 3-3 point",
}


def signature_section(cfg, P, T: int, pre: list[int], contrasts: dict, main_b: str) -> dict:
    """Year-by-year shares of interpretable opening signatures, era contrasts, and a figure.
    Uses all cleaned games of each year (shares are not biased by sample size)."""
    from goera.openings import signatures
    from goera.stats import wilson

    eras = cfg["eras"]
    g = pd.read_parquet(P.processed / "games.parquet", columns=["year", "moves"])
    g = g[(g.year >= eras["long_term"][0]) & (g.year <= T)].reset_index(drop=True)
    sig = signatures(g["moves"].tolist())
    rows = []
    for key in SIG_LABELS:
        d = pd.DataFrame({"year": g.year, "x": sig[key]}).groupby("year").x.agg(["sum", "size"])
        lo, hi = wilson(d["sum"], d["size"])
        rows.append(pd.DataFrame({"signature": key, "year": d.index, "n": d["size"].values, "k": d["sum"].values,
                                  "share": (d["sum"] / d["size"]).values, "lo": lo, "hi": hi}))
    inv = pd.DataFrame({"year": g.year, "m": sig["early_33_move"]})
    med = inv[inv.m > 0].groupby("year").m.median()
    tab = pd.concat(rows, ignore_index=True)
    tab = tab.merge(med.rename("early_33_median_move").reset_index(), on="year", how="left")
    tab.loc[tab.signature != "early_33", "early_33_median_move"] = np.nan
    tab.to_csv(P.tables / "table_p1_signatures.csv", index=False)

    # era contrasts on per-year shares (same year-level inference as P1)
    era_rows, out = [], {}
    for key in SIG_LABELS:
        s = tab[tab.signature == key].set_index("year")["share"]
        for name, post_years in contrasts.items():
            Xp = s.reindex(pre).to_numpy()[:, None]
            Xq = s.reindex(list(post_years)).dropna().to_numpy()[:, None]
            rng = rng_for(cfg.seed, "p1", "sig", key, name)
            d, lo, hi = year_boot_diff(Xp, Xq, cfg["sampling"]["n_boot_years"], rng)
            p = year_perm_p(Xp, Xq)
            era_rows.append(dict(signature=key, contrast=name, pre_mean=Xp.mean(), post_mean=Xq.mean(),
                                 delta=d[0], lo=lo[0], hi=hi[0], p_perm=p[0]))
    era = pd.DataFrame(era_rows)
    era.to_csv(P.tables / "table_p1_signatures_era.csv", index=False)
    for r in era[era.contrast == main_b].itertuples():
        out[r.signature] = {"pre": r.pre_mean, "post": r.post_mean, "delta": r.delta, "ci95": [r.lo, r.hi],
                            "p_perm": r.p_perm}
    signature_placebo(P, tab, eras)

    fig_signatures(P, tab, era, pre, list(range(eras["post_start"], T + 1)), main_b)
    for k, v in out.items():
        print(f"  signature {k}: {100 * v['pre']:.1f}% -> {100 * v['post']:.1f}%  p={v['p_perm']:.4f}")
    return out


def signature_placebo(P, tab: pd.DataFrame, eras) -> pd.DataFrame:
    """Post-hoc: the 3-year block placebo design of 12_p1_placebo.py applied to the yearly signature shares.

    Block A = b-5..b-3, block B = b..b+2, b = 1995..T-2; b = post_start is the AI contrast (2013-15 vs 2018-20);
    pairs with no transition year in either block are placebos (20). Statistic: mean(B) - mean(A) of the yearly
    shares (all games of each year, every year weighted equally), compared by size |delta| as in 12_p1_placebo.py.
    Output: <tables>/table_p1_signatures_placebo.csv, one row per signature x b.
    """
    t0, t1 = eras["transition"]
    rows = []
    for key in SIG_LABELS:
        s = tab[tab.signature == key].set_index("year")["share"]
        first, last = int(s.index.min()), int(s.index.max())
        for b in range(first + 5, last - 2 + 1):
            A, Bk = list(range(b - 5, b - 2)), list(range(b, b + 3))
            yrs = A + Bk
            role = "ai" if b == eras["post_start"] else (
                "placebo" if max(yrs) < t0 or min(yrs) > t1 else "excluded")
            rows.append(dict(signature=key, b=b, role=role, A=f"{A[0]}-{A[-1]}", B=f"{Bk[0]}-{Bk[-1]}",
                             mean_A=s.reindex(A).mean(), mean_B=s.reindex(Bk).mean(),
                             delta=s.reindex(Bk).mean() - s.reindex(A).mean()))
    d = pd.DataFrame(rows)
    plc = d[d.role == "placebo"].assign(size=lambda x: x.delta.abs())
    ai = d[d.role == "ai"].set_index("signature").delta
    summ = plc.groupby("signature")["size"].agg(n_placebo="size", placebo_max="max")
    summ["ai_delta"] = ai
    summ["n_placebo_ge_ai"] = plc.groupby("signature").apply(lambda g: int((g["size"] >= abs(ai[g.name])).sum()))
    d.to_csv(P.tables / "table_p1_signatures_placebo.csv", index=False)
    for key, r in summ.iterrows():
        print(f"  signature placebo {key}: AI {100 * r.ai_delta:+.1f} pp, placebo max |delta| "
              f"{100 * r.placebo_max:.1f} pp, {int(r.n_placebo_ge_ai)} of {int(r.n_placebo)} placebos >= AI")
    return d


def fig_signatures(P, tab: pd.DataFrame, era: pd.DataFrame, pre: list[int], post_years: list[int],
                   main_b: str) -> None:
    """Three small multiples: yearly share with Wilson band and era means (inputs: the two signature tables)."""
    T = post_years[-1]
    fig, axes = pl.plt.subplots(1, 3, figsize=(7.6, 3.0), sharex=True)
    for ax, key in zip(axes, SIG_LABELS):
        t = tab[tab.signature == key]
        ax.fill_between(t.year, 100 * t.lo, 100 * t.hi, color=pl.INK2, alpha=0.18, lw=0)
        ax.plot(t.year, 100 * t.share, color=pl.INK2, lw=1.4, marker="o", ms=2.2,
                label="Yearly share (band: 95% Wilson CI)")
        r = era[(era.signature == key) & (era.contrast == main_b)].iloc[0]
        for yrs, m, c, lab in ((pre, r.pre_mean, pl.BLUE, f"Pre-AI mean {pre[0]}–{pre[-1]}"),
                               (post_years, r.post_mean, pl.ORANGE, f"Post-AI mean {post_years[0]}–{post_years[-1]}")):
            ax.plot([yrs[0] - 0.4, yrs[-1] + 0.4], [100 * m, 100 * m], color=c, lw=2.2, label=lab)
        pl.boundary_line(ax, label=False)
        ax.set_title(SIG_LABELS[key], loc="left", fontsize=8.5)
        ax.text(0.03, 0.97, f"{100 * r.pre_mean:.1f}% → {100 * r.post_mean:.1f}%\np = {r.p_perm:.4f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=pl.INK)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Year")
        ax.set_ylabel("Share of games  [%]", fontsize=8)
        ax.tick_params(labelsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.1))
    n_min, n_max = int(tab.n.min()), int(tab.n.max())
    fig.text(0.01, -0.16, f"All cleaned games of each year, n = {n_min:,}–{n_max:,} per year "
                          f"({int(tab[tab.signature == 'first_33'].n.sum()):,} games, {tab.year.min()}–{T}). "
                          f"Vertical line: 2016. p: exact year-label permutation test, pre vs post.",
             fontsize=7.2, color=pl.INK2)
    fig.tight_layout()
    pl.save(fig, "fig_p1_signatures", P.figures)


def main() -> None:
    cfg, ns = cli(__doc__, [(("--signatures-only",), dict(
        action="store_true", help="from table_p1_signatures*.csv only: redraw fig_p1_signatures and rebuild "
                                  "table_p1_signatures_placebo.csv (no entropy computation)"))])
    P, c1, eras, smp = cfg.paths, cfg["p1"], cfg["eras"], cfg["sampling"]
    if ns.signatures_only:
        tab = pd.read_csv(P.tables / "table_p1_signatures.csv")
        era = pd.read_csv(P.tables / "table_p1_signatures_era.csv")
        signature_placebo(P, tab, eras)
        pl.setup()
        fig_signatures(P, tab, era, list(range(eras["pre"][0], eras["pre"][1] + 1)),
                       list(range(eras["post_start"], int(tab.year.max()) + 1)), f"boundary_{eras['post_start']}")
        return
    t0 = time.time()
    K, B, n_boot = c1["k_max"], smp["B"], smp["n_boot_years"]

    pref = pd.read_parquet(P.processed / "prefixes.parquet")
    ids = pref[[f"p{k:02d}" for k in range(1, K + 1)]].to_numpy()
    years = pref["year"].to_numpy().astype(int)
    counts = pd.Series(years).value_counts().sort_index()

    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    N, y_bottleneck = choose_n_per_year(counts, range(pre[0], T + 1), smp["n_cap"], smp["n_frac"])
    main_years = contiguous_years(counts, T, eras["long_term"][0], N)
    lt_years = list(range(eras["long_term"][0], T + 1))
    N_lt, y_lt = choose_n_per_year(counts, lt_years, smp["n_cap"], smp["n_frac"])
    print(f"T={T}  N={N} (bottleneck {y_bottleneck})  main years {main_years[0]}-{main_years[-1]}  "
          f"long-term N={N_lt} (bottleneck {y_lt})")

    # ---- profiles (cached) ---------------------------------------------------------------------
    prof = load_or_compute(P.interim / f"p1_H_N{N}_B{B}.npz",
                           lambda: yearly_profiles(ids, years, main_years, N, B, cfg.seed), cfg.force)
    jsp = load_or_compute(P.interim / f"p1_JS_N{N}_B{B}.npz",
                          lambda: js_profiles(ids, years, main_years, pre, N, B, cfg.seed), cfg.force)
    K_lt = min(8, K)
    lt = load_or_compute(P.interim / f"p1_Hlt_N{N_lt}_B{B}.npz",
                         lambda: yearly_profiles(ids[:, :K_lt], years, lt_years, N_lt, B, cfg.seed, tag="p1lt"),
                         cfg.force)
    print(f"profiles ready ({time.time() - t0:.0f}s)")

    Y = np.asarray(main_years)
    Hb = prof["H_cond"].mean(1)  # (Y, K+1)
    H_lo, H_hi = np.percentile(prof["H_cond"], [2.5, 97.5], axis=1)
    c_prev = prof["c_prev"].mean(1)
    JSb = jsp["js"].mean(1)
    JS_lo, JS_hi = np.percentile(jsp["js"], [2.5, 97.5], axis=1)
    floor = jsp["floor"].mean(0)
    c_self = jsp["c_self"].mean(1)
    unrel_H = c_prev > c1["reliability_c"]
    unrel_JS = c_self > c1["reliability_c"]

    analysis = (Y >= pre[0]) & (Y <= T)
    ks = np.arange(1, K + 1)
    ok_k = ~unrel_H[analysis][:, 1:].any(0)  # reliable in every analysis year
    k_star = int(ks[ok_k].max()) if ok_k[0] else 0
    if k_star and not ok_k[:k_star].all():
        k_star = int(np.argmin(ok_k))  # first unreliable depth - 1
    js_ok_k = ~unrel_JS[analysis][:, 1:].any(0)
    # Figures mark reliability by m_k / N (the joint entropy H(S_k) needs it), a stricter
    # rule adopted on 2026-12-06; k_star above keeps the original pre-registered rule for the verdict record.
    k_fig = int(np.argmin(js_ok_k)) if not js_ok_k.all() else int(ks.max())
    print(f"k* = {k_star} (pre-registered rule), reliable depth for figures (m_k / N) = {k_fig}")

    # ---- table_p1 ------------------------------------------------------------------------------
    rows = []
    for i, y in enumerate(Y):
        for k in ks:
            rows.append(dict(year=int(y), k=int(k), N=N, n_year=int(counts[y]),
                             H_mean=Hb[i, k], H_lo=H_lo[i, k], H_hi=H_hi[i, k],
                             H_joint_mean=prof["H_mm"][i, :, k].mean(), m_mean=prof["m"][i, :, k].mean(),
                             c_prev_mean=c_prev[i, k], reliable=not unrel_H[i, k],
                             js_mean=JSb[i, k], js_lo=JS_lo[i, k], js_hi=JS_hi[i, k], js_floor=floor[k],
                             js_excess=JSb[i, k] - floor[k], c_self_mean=c_self[i, k],
                             js_reliable=not unrel_JS[i, k]))
    pd.DataFrame(rows).to_csv(P.tables / "table_p1.csv", index=False)

    Ylt = np.asarray(lt["years"])
    lt_rows = [dict(year=int(y), k=int(k), N=N_lt, n_year=int(counts[y]), H_mean=lt["H_cond"][i, :, k].mean(),
                    H_lo=np.percentile(lt["H_cond"][i, :, k], 2.5), H_hi=np.percentile(lt["H_cond"][i, :, k], 97.5),
                    c_prev_mean=lt["c_prev"][i, :, k].mean())
               for i, y in enumerate(Ylt) for k in range(1, K_lt + 1)]
    pd.DataFrame(lt_rows).to_csv(P.tables / "table_p1_longterm.csv", index=False)

    # ---- era contrasts -------------------------------------------------------------------------
    def rows_for(year_set):
        return np.isin(Y, list(year_set))

    contrasts = {f"boundary_{b}": range(b, T + 1) for b in cfg["boundaries"]}
    ep = cfg["eras"]["early_post"]
    contrasts["early_post"] = range(ep[0], ep[1] + 1)
    contrasts["late_post"] = range(ep[1] + 1, T + 1)
    contrasts = {k: v for k, v in contrasts.items() if np.isin(Y, list(v)).sum() > 0}
    era_rows = []
    # H_joint (joint entropy H(S_k), the diversity of whole k-move openings) was added post hoc on 2026-12-07;
    # its reliability is m_k / N, the same rule as JS.
    H_joint = prof["H_mm"].mean(1)  # (Y, K+1)
    for metric, X, rel in (("H", Hb, ks <= k_star), ("JS", JSb, js_ok_k), ("H_joint", H_joint, js_ok_k)):
        for name, post_years in contrasts.items():
            pm, qm = rows_for(pre), rows_for(post_years)
            rng = rng_for(cfg.seed, "p1", "boot", metric, name)
            d, lo, hi = year_boot_diff(X[pm], X[qm], n_boot, rng)
            p = year_perm_p(X[pm], X[qm])
            mpre, mpost = X[pm].mean(0), X[qm].mean(0)
            for k in ks:
                era_rows.append(dict(contrast=name, metric=metric, k=int(k), pre_mean=mpre[k], post_mean=mpost[k],
                                     delta=d[k], lo=lo[k], hi=hi[k],
                                     p_perm=p[k], n_pre_years=int(pm.sum()), n_post_years=int(qm.sum()),
                                     n_relabelings=n_relabelings(int(pm.sum()), int(qm.sum())),
                                     reliable=bool(rel[k - 1])))
    era = pd.DataFrame(era_rows)
    era.to_csv(P.tables / "table_p1_era.csv", index=False)

    # ---- H1 verdict (pre-registered rule, see README.md) -----------------------------------------
    main_b = f"boundary_{eras['post_start']}"
    eH = era[era.metric == "H"].set_index(["contrast", "k"])
    K1 = list(range(1, min(5, k_star) + 1))

    def sig(r, sign):
        return (r.p_perm < 0.05) and ((r.hi < 0) if sign < 0 else (r.lo > 0))

    dec, inc, transient = [], [], []
    for k in K1:
        r = eH.loc[(main_b, k)]
        other_neg = all(eH.loc[(f"boundary_{b}", k)].delta < 0 for b in cfg["boundaries"])
        if sig(r, -1) and other_neg:
            dec.append(k)
        if sig(r, +1):
            inc.append(k)
        if "early_post" in contrasts and "late_post" in contrasts:
            re_, rl = eH.loc[("early_post", k)], eH.loc[("late_post", k)]
            if sig(re_, +1) and (rl.lo <= 0 <= rl.hi):
                transient.append(k)
    half = len(K1) / 2
    if not K1:
        verdict = "undetermined (k* = 0)"
    elif len(dec) > half and not inc:
        verdict = "supported (convergence)"
    elif len(transient) > half:
        verdict = "supported (transient rise, return)"
    elif dec or transient:
        verdict = "mixed"
    else:
        verdict = "rejected"
    print(f"H1: {verdict}  (decrease k={dec}, increase k={inc}, transient k={transient}, K1={K1})")

    mb = era[(era.contrast == main_b)]
    summary = {
        "N": N, "B": B, "T": T, "bottleneck_year": y_bottleneck, "main_years": [int(Y[0]), int(Y[-1])],
        "N_longterm": N_lt, "k_star": k_star, "K1": K1, "verdict": verdict,
        "k_decrease": dec, "k_increase": inc, "k_transient": transient,
        "delta_H_by_k": {int(r.k): r.delta for r in mb[mb.metric == "H"].itertuples()},
        "ci95": {int(r.k): [r.lo, r.hi] for r in mb[mb.metric == "H"].itertuples()},
        "p_perm": {int(r.k): r.p_perm for r in mb[mb.metric == "H"].itertuples()},
        "delta_JS_by_k": {int(r.k): r.delta for r in mb[mb.metric == "JS"].itertuples()},
        "js_ci95": {int(r.k): [r.lo, r.hi] for r in mb[mb.metric == "JS"].itertuples()},
        "js_p_perm": {int(r.k): r.p_perm for r in mb[mb.metric == "JS"].itertuples()},
        "js_floor": {int(k): floor[k] for k in ks},
        "seconds": round(time.time() - t0, 1),
    }
    write_json(summary, P.results / "p1.json")

    # ---- figures -------------------------------------------------------------------------------
    pl.setup()
    n_note = f"N = {N:,} games per year, B = {B} subsamples (no replacement); hatched: c(k) > 0.5"
    pre_mask = np.isin(Y, pre)
    Hdev = Hb - Hb[pre_mask].mean(0)

    # heatmaps show depths up to a few beyond k* (deeper rows are all hatched); the table has all k
    K_show = int(min(K, max(k_star + 4, 8)))
    ys = list(range(1, K_show + 1))
    S = slice(1, K_show + 1)
    xt = [y for y in Y if y % 2 == 0]

    def finish_heatmaps(fig, axes, caption):
        for ax in axes:
            ax.set_ylabel("Move depth k")
            ax.set_yticks(ys)
            ax.set_xticks(xt)
            pl.boundary_line(ax, label=False)
        axes[1].set_xlabel("Year")
        fig.text(0.01, 0.005, caption, fontsize=7.5, color=pl.INK2, ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.04, 1, 1))

    fig, axes = pl.plt.subplots(2, 1, figsize=(7.4, 6.4), sharex=True)
    pl.heatmap_hatched(axes[0], Hb[:, S].T, list(Y), ys, pl.SEQ_CMAP,
                       Normalize(np.nanmin(Hb[:, 1:]), np.nanmax(Hb[:, 1:])), unrel_JS[:, S].T,
                       "H(X_k | S_{k-1})  [bits]")
    lim = np.nanmax(np.abs(np.where(unrel_JS, np.nan, Hdev))[:, 1:])
    pl.heatmap_hatched(axes[1], Hdev[:, S].T, list(Y), ys, pl.DIV_CMAP, TwoSlopeNorm(0, -lim, lim),
                       unrel_JS[:, S].T, "difference from 2010–15 mean  [bits]")
    axes[0].set_title("(a) Conditional entropy of the k-th move by year (line: 2016)", loc="left")
    axes[1].set_title("(b) Change relative to the pre-AI baseline 2010–2015 (red = more diverse)", loc="left")
    for ax in axes:
        ax.axhline(k_fig + 0.5, color=pl.INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(Y[-1] + 0.45, k_fig + 0.45, f"k* = {k_fig}", va="bottom", ha="right", fontsize=7.5, color=pl.INK)
    finish_heatmaps(fig, axes, f"N = {N:,} games per year, B = {B} subsamples without replacement. "
                               f"Hatched cells: c(k) = distinct S_k / N > 0.5 (estimate unreliable).")
    pl.save(fig, "fig_p1_entropy_heatmap", P.figures)

    fig, axes = pl.plt.subplots(2, 1, figsize=(7.4, 6.4), sharex=True)
    pl.heatmap_hatched(axes[0], JSb[:, S].T, list(Y), ys, pl.SEQ_CMAP, Normalize(0, np.nanmax(JSb[:, 1:])),
                       unrel_JS[:, S].T, "JS divergence  [bits]")
    exc = JSb - floor
    lim = np.nanmax(np.abs(np.where(unrel_JS, np.nan, exc))[:, 1:])
    pl.heatmap_hatched(axes[1], exc[:, S].T, list(Y), ys, pl.DIV_CMAP, TwoSlopeNorm(0, -lim, lim),
                       unrel_JS[:, S].T, "JS minus noise floor  [bits]")
    axes[0].set_title("(a) JS divergence of the k-move opening distribution from the 2010–15 base", loc="left")
    axes[1].set_title("(b) Excess over the noise floor (JS of two disjoint base samples)", loc="left")
    finish_heatmaps(fig, axes, f"N = {N:,} games per year and per base sample, B = {B}. Pre-AI years use a "
                               f"base that excludes that year. Hatched: distinct S_k / N > 0.5 (JS saturates).")
    pl.save(fig, "fig_p1_js_heatmap", P.figures)

    # lines
    lines_k = [k for k in c1["lines_k"] if k <= K]
    fig, axes = pl.plt.subplots(2, 3, figsize=(7.6, 5.0), sharex=True)
    rng = rng_for(cfg.seed, "p1", "era_ci")
    post_years = list(range(eras["post_start"], T + 1))
    pm, qm = np.isin(Y, pre), np.isin(Y, post_years)
    m_pre, lo_pre, hi_pre = era_ci(Hb[pm], rng, n_boot)
    m_post, lo_post, hi_post = era_ci(Hb[qm], rng, n_boot)
    for ax, k in zip(axes.ravel(), lines_k):
        reliable = k <= k_fig
        tentative = k == k_fig + 1
        col = pl.INK2 if reliable else "#b0b0b0"
        ax.fill_between(Y, H_lo[:, k], H_hi[:, k], color=col, alpha=0.18, lw=0)
        ax.plot(Y, Hb[:, k], color=col, lw=1.4, marker="o", ms=2.8, label="Yearly estimate (band: 2.5–97.5% of subsamples)")
        for (m, lo, hi, yrs, c, lab) in ((m_pre, lo_pre, hi_pre, pre, pl.BLUE, f"Pre-AI mean {pre[0]}–{pre[-1]} (95% CI)"),
                                          (m_post, lo_post, hi_post, post_years, pl.ORANGE,
                                           f"Post-AI mean {post_years[0]}–{post_years[-1]} (95% CI)")):
            x0, x1 = yrs[0] - 0.4, yrs[-1] + 0.4
            ax.fill_between([x0, x1], lo[k], hi[k], color=c, alpha=0.22, lw=0)
            ax.plot([x0, x1], [m[k], m[k]], color=c, lw=2, label=lab)
        pl.boundary_line(ax, label=False)
        r = eH.loc[(main_b, k)]
        ttl = f"k = {k}" + ("" if reliable else (" (tent.)" if tentative else " (unreliable)"))
        ax.set_title(ttl, loc="left", color=pl.INK if reliable else pl.INK2, fontsize=9.0 if reliable else 8.2)
        if reliable or tentative:
            ptxt = f"p = {r.p_perm:.4f}" if r.p_perm < 0.001 else f"p = {r.p_perm:.3f}"
            ax.set_title(f"Δ {r.delta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}], {ptxt}", loc="right",
                         fontsize=6.5, color=pl.INK2)
        ax.tick_params(labelsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("H(X_k | S_{k-1})  [bits]")
    for ax in axes[1]:
        ax.set_xlabel("Year")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Conditional entropy of the k-th move by year (vertical line: 2016)", x=0.01, ha="left",
                 fontsize=10, color=pl.INK)
    fig.text(0.01, -0.085, f"N = {N:,} games per year, B = {B} subsamples. Δ = post − pre with 95% CI from a "
                           f"stratified bootstrap over years; p = exact year-label permutation test.",
             fontsize=7.5, color=pl.INK2)
    fig.tight_layout()
    pl.save(fig, "fig_p1_entropy_lines", P.figures)

    # long-term context
    fig, axes = pl.plt.subplots(2, 2, figsize=(7.4, 4.6), sharex=True)
    for ax, k in zip(axes.ravel(), range(1, 5)):
        m = lt["H_cond"][:, :, k]
        ax.fill_between(Ylt, np.percentile(m, 2.5, 1), np.percentile(m, 97.5, 1), color=pl.BLUE, alpha=0.18, lw=0)
        ax.plot(Ylt, m.mean(1), color=pl.BLUE, lw=1.4, marker="o", ms=2.4)
        pl.era_spans(ax, {"pre": eras["pre"], "transition": eras["transition"], "post": [eras["post_start"], T]})
        pl.boundary_line(ax, label=False)
        ax.set_title(f"k = {k}", loc="left")
        ax.tick_params(labelsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("H(X_k | S_{k-1})  [bits]")
    for ax in axes[1]:
        ax.set_xlabel("Year")
    fig.suptitle(f"Long-term context {Ylt[0]}–{Ylt[-1]} at a common smaller sample size", x=0.01, ha="left",
                 fontsize=10, color=pl.INK)
    fig.text(0.01, -0.03, f"N = {N_lt:,} games per year (bottleneck {y_lt}), B = {B}; band: 2.5–97.5% of "
                          f"subsamples. Shading: pre 2010–15, transition 2016–17, post 2018–{T}.",
             fontsize=7.5, color=pl.INK2)
    fig.tight_layout()
    pl.save(fig, "fig_p1_longterm", P.figures)

    summary["signatures"] = signature_section(cfg, P, T, pre, contrasts, main_b)
    write_json(summary, P.results / "p1.json")

    print(f"done in {time.time() - t0:.0f}s")
    show = era[(era.contrast == main_b) & (era.k <= max(8, k_star))]
    print(show.pivot(index="k", columns="metric", values=["delta", "lo", "hi", "p_perm"]).round(4).to_string())


if __name__ == "__main__":
    sys.exit(main())
