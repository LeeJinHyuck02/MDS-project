"""P3: topology of the board at move n = 100 - cubical persistence of influence maps (H3).

Outputs
  <tables>/table_p3_tests.csv   summary tests (F_A), Betti L2 tests (F_B), energy tests (+ sensitivity)
  <tables>/table_p3_summaries_by_year.csv
  <figures>/fig_p3_examples, fig_p3_betti_curves, fig_p3_summary_shift
  <results>/p3.json
"""
from __future__ import annotations

import itertools
import pickle
import sys
import time

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.config import cli, rng_for, write_json
from goera.influence import boards_from_blobs, phi
from goera.sample import allocate, choose_n_per_year, last_complete_year
from goera.stats import holm, year_boot_diff, year_perm_p
from goera.tda import (KEYS, betti_curves, betti_grid, diagrams, diagrams_cached, energy_game_perm_test,
                       energy_stat, energy_year_block_test, load_boards, w1_matrices)

FA = [f"{k}_{s}" for k in KEYS for s in ("total", "entropy", "count_tau0.5")]
EXTRA = ["phi_range"] + [f"{k}_count_tau1" for k in KEYS] + [f"{k}_{s}_ne" for k in KEYS for s in ("total", "entropy")]


def year_means(df: pd.DataFrame, cols, years) -> np.ndarray:
    m = df.groupby("year")[cols].mean()
    return m.reindex(years).to_numpy()


def energy_sample(summ: pd.DataFrame, pre, post, per_era: int, rng) -> np.ndarray:
    """Row indices: per_era games from the pre years and per_era from the post years, year-balanced."""
    out = []
    for yrs in (pre, post):
        alloc = allocate(per_era, list(yrs))
        for y in yrs:
            idx = np.flatnonzero(summ["year"].to_numpy() == y)
            k = min(alloc[y], idx.size)
            if k < alloc[y]:
                print(f"  [warn] year {y}: {idx.size} games < quota {alloc[y]} (only possible in --sample runs)")
            out.append(rng.choice(idx, size=k, replace=False))
    return np.concatenate(out)


def energy_suite(diags, rows, years_rows, pre, post, workers, n_perm, rng, per_type: bool = True) -> dict:
    """W1 matrices for the four diagram types on the selected rows, energy statistics and tests."""
    mats = w1_matrices({k: [diags[i][k][0] for i in rows] for k in KEYS}, workers)
    D = sum(mats.values())
    lab = np.isin(years_rows, post)
    out = {}
    obs, p_year, n_rel = energy_year_block_test(D, years_rows, pre, post)
    _, p_game = energy_game_perm_test(D, lab, n_perm, rng)
    out["sum"] = dict(E=obs, p_year=p_year, p_game=p_game, n_relabelings=n_rel)
    if per_type:
        for k, M in mats.items():
            o, py, _ = energy_year_block_test(M, years_rows, pre, post)
            out[k] = dict(E=o, p_year=py, p_game=np.nan, n_relabelings=n_rel)
    out["_D"] = D
    return out


def main() -> None:
    cfg, _ = cli(__doc__)
    P, c3, eras, smp = cfg.paths, cfg["p3"], cfg["eras"], cfg["sampling"]
    t0 = time.time()
    n, sigma, taus = c3["n"], c3["sigma"], c3["taus"]
    workers, seed = cfg.workers, cfg.seed

    summ, diags = diagrams_cached(P, n, sigma, taus, workers, cfg.force)
    print(f"diagrams for {len(summ):,} games at n = {n}, sigma = {sigma} ({time.time() - t0:.0f}s)")
    years_all = summ["year"].to_numpy().astype(int)
    counts_prefix = pd.read_parquet(P.processed / "prefixes.parquet", columns=["year"])["year"].value_counts()
    T = last_complete_year(counts_prefix.sort_index(), eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))
    n_boot = smp["n_boot_years"]
    main_b = f"boundary_{eras['post_start']}"
    rows_out = []

    # ---- (a) F_A summary tests: year means, bootstrap CI, exact year permutation; game-level secondary
    cols = FA + EXTRA
    Ypre, Ypost = year_means(summ, cols, pre), year_means(summ, cols, post)
    rng = rng_for(seed, "p3", "boot")
    d, lo, hi = year_boot_diff(Ypre, Ypost, n_boot, rng)
    p_year = year_perm_p(Ypre, Ypost)
    sel = summ[np.isin(years_all, pre + post)]
    N3, _ = choose_n_per_year(sel["year"].value_counts(), pre + post, smp["n_cap"], smp["n_frac"])
    rng = rng_for(seed, "p3", "game_perm_sample")
    bal = energy_sample(summ, pre, post, N3 * len(pre), rng)  # year-balanced game sample, equal size per era
    X = summ.iloc[bal][cols].to_numpy(dtype=float)
    lab = np.isin(years_all[bal], post)
    obs_g = X[lab].mean(0) - X[~lab].mean(0)
    rng = rng_for(seed, "p3", "game_perm")
    cnt = np.zeros(len(cols))
    for _ in range(c3["n_perm_summary"]):
        pl_ = rng.permutation(lab)
        cnt += np.abs(X[pl_].mean(0) - X[~pl_].mean(0)) >= np.abs(obs_g) - 1e-12
    p_game = (cnt + 1) / (c3["n_perm_summary"] + 1)
    sd = summ[np.isin(years_all, pre + post)][cols].std().to_numpy()
    p_holm = np.full(len(cols), np.nan)
    p_holm[: len(FA)] = holm(p_year[: len(FA)])
    for j, cname in enumerate(cols):
        key = "_".join(cname.split("_")[:2]) if cname != "phi_range" else ""
        rows_out.append(dict(test="summary", family="F_A" if j < len(FA) else "extra", feature=cname,
                             ftype=key.split("_")[0] if key else "", dim=key.split("_")[1] if key else "",
                             contrast=main_b, pre=Ypre[:, j].mean(), post=Ypost[:, j].mean(), obs=d[j], lo=lo[j],
                             hi=hi[j], std_effect=d[j] / sd[j] if sd[j] > 0 else np.nan, p_year=p_year[j],
                             p_game=p_game[j], p_holm=p_holm[j], n_pre=int(np.isin(years_all, pre).sum()),
                             n_post=int(np.isin(years_all, post).sum())))
    by_year = summ.groupby("year")[cols].mean()
    by_year.insert(0, "n_games", summ.groupby("year").size())
    by_year.to_csv(P.tables / "table_p3_summaries_by_year.csv")
    print(f"F_A done ({time.time() - t0:.0f}s)")

    # ---- (b) F_B Betti curves: year-mean curves, L2 distance of era means, exact year permutation
    an_rows = np.flatnonzero(np.isin(years_all, pre + post))
    rng = rng_for(seed, "p3", "grid")
    gsel = rng.choice(an_rows, size=min(5000, an_rows.size), replace=False)
    grids = {f: betti_grid([diags[i] for i in gsel], f, tuple(c3["betti_quantiles"]), c3["n_thresholds"])
             for f in ("phi", "neg")}
    yrs14 = pre + post
    curves = {}
    fb = []
    for key in KEYS:
        grid = grids[key.split("_")[0]]
        C = betti_curves([diags[i] for i in an_rows], key, grid)
        yy = years_all[an_rows]
        Yc = np.stack([C[yy == y].mean(0) for y in yrs14])  # (14, m)
        dt = grid[1] - grid[0]
        A, Bm = Yc[: len(pre)], Yc[len(pre):]
        obs = float(np.sqrt(((Bm.mean(0) - A.mean(0)) ** 2).sum() * dt))
        tot = Yc.sum(0)
        vals = []
        for combo in itertools.combinations(range(len(yrs14)), len(pre)):
            s_pre = Yc[list(combo)].sum(0)
            dm = (tot - s_pre) / len(post) - s_pre / len(pre)
            vals.append(np.sqrt((dm ** 2).sum() * dt))
        p = float((np.asarray(vals) >= obs - 1e-12).mean())
        rng = rng_for(seed, "p3", "betti_boot", key)
        ip = rng.integers(0, len(pre), (2000, len(pre)))
        iq = rng.integers(0, len(post), (2000, len(post)))
        curves[key] = dict(grid=grid, pre=A.mean(0), post=Bm.mean(0),
                           pre_lo=np.percentile(A[ip].mean(1), 2.5, 0), pre_hi=np.percentile(A[ip].mean(1), 97.5, 0),
                           post_lo=np.percentile(Bm[iq].mean(1), 2.5, 0), post_hi=np.percentile(Bm[iq].mean(1), 97.5, 0),
                           diff_lo=np.percentile(Bm[iq].mean(1) - A[ip].mean(1), 2.5, 0),
                           diff_hi=np.percentile(Bm[iq].mean(1) - A[ip].mean(1), 97.5, 0))
        fb.append(dict(test="betti_L2", family="F_B", feature=key, ftype=key.split("_")[0], dim=key.split("_")[1],
                       contrast=main_b, obs=obs, p_year=p))
    ph = holm([r["p_year"] for r in fb])
    for r, h in zip(fb, ph):
        r["p_holm"] = h
        rows_out.append(r)
        curves[r["feature"]].update(L2=r["obs"], p=r["p_year"], p_holm=h)
    print(f"F_B done ({time.time() - t0:.0f}s)")

    # ---- (c) energy test on W1 distances (primary H3 test) + sensitivity -------------------------
    per_era = c3["w1_per_era"]
    rng = rng_for(seed, "p3", "energy_sample")
    rows_e = energy_sample(summ, pre, post, per_era, rng)
    yrs_e = years_all[rows_e]
    ecache = P.interim / f"p3_energy_n{n}_s{sigma:g}_m{per_era}.pkl"
    if ecache.exists() and not cfg.force:
        with open(ecache, "rb") as fh:
            main_e, sens = pickle.load(fh)
        print(f"[cache] energy results loaded from {ecache.name}")
    else:
        main_e, sens = run_energy(cfg, P, summ, diags, rows_e, yrs_e, years_all, pre, post, T, n, sigma, per_era,
                                  workers, seed, t0)
        with open(ecache, "wb") as fh:
            pickle.dump((main_e, sens), fh)
    pt = holm([main_e[k]["p_year"] for k in KEYS])
    rows_out.append(dict(test="energy", family="primary", feature="W1 sum of 4 types", contrast=main_b, sigma=sigma,
                         obs=main_e["sum"]["E"], p_year=main_e["sum"]["p_year"], p_game=main_e["sum"]["p_game"],
                         n_pre=per_era, n_post=per_era))
    for k, h in zip(KEYS, pt):
        rows_out.append(dict(test="energy", family="per_type", feature=k, ftype=k.split("_")[0], dim=k.split("_")[1],
                             contrast=main_b, sigma=sigma, obs=main_e[k]["E"], p_year=main_e[k]["p_year"], p_holm=h,
                             n_pre=per_era, n_post=per_era))

    for key, r in sens.items():
        kind, val = key.split("_", 1)
        rows_out.append(dict(test="energy", family="sensitivity", feature="W1 sum of 4 types",
                             contrast=main_b if kind == "sigma" else key, sigma=float(val) if kind == "sigma" else sigma,
                             obs=r["E"], p_year=r["p_year"], n_pre=per_era, n_post=per_era))

    tab = pd.DataFrame(rows_out)
    tab.to_csv(P.tables / "table_p3_tests.csv", index=False)

    # ---- H3 verdict (pre-registered) ---------------------------------------------------------------
    prim = main_e["sum"]["p_year"] < 0.05
    sens_ok = all(v["p_year"] < 0.05 for v in sens.values())
    verdict = "supported" if (prim and sens_ok) else ("mixed" if prim else "rejected")
    fa = tab[(tab.family == "F_A")]
    sig_fa = fa[fa.p_holm < 0.05].feature.tolist()
    sig_fb = [r["feature"] for r in fb if r["p_holm"] < 0.05]
    # overall verdict (rule added after seeing the result, as for H2): keep the pre-registered verdict
    # alongside, and report "mixed" when a "rejected" primary test sits next to significant pre-registered
    # family tests (Holm) or significant sensitivity runs - or when "supported" fails a sensitivity run.
    sens_sig = [k for k, v in sens.items() if v["p_year"] < 0.05]
    max_effect = float(tab[tab.family == "F_A"].std_effect.abs().max())
    if verdict == "rejected" and (sig_fa or sig_fb or sens_sig):
        overall = "mixed"
    else:
        overall = verdict
    print(f"H3 (pre-registered): {verdict}; overall: {overall}; F_A significant after Holm: {sig_fa}; "
          f"F_B: {sig_fb}; significant sensitivity runs: {sens_sig}; max |effect| {max_effect:.3f} SD")
    write_json({
        "n": n, "sigma": sigma, "T": T, "per_era_energy": per_era, "verdict": overall,
        "verdict_pre_registered": verdict,
        "verdict_notes": {"significant_sensitivity_runs": sens_sig, "max_abs_std_effect_F_A": max_effect},
        "energy_stat": main_e["sum"]["E"], "p_value": main_e["sum"]["p_year"], "p_value_game_level": main_e["sum"]["p_game"],
        "n_relabelings": main_e["sum"]["n_relabelings"],
        "energy_per_type": {k: {"E": main_e[k]["E"], "p_year": main_e[k]["p_year"]} for k in KEYS},
        "sensitivity": {k: {"E": v["E"], "p_year": v["p_year"]} for k, v in sens.items()},
        "F_A_significant_holm": sig_fa, "F_B_significant_holm": sig_fb,
        "n_games_pre": int(np.isin(years_all, pre).sum()), "n_games_post": int(np.isin(years_all, post).sum()),
        "seconds": round(time.time() - t0, 1),
    }, P.results / "p3.json")

    # ---- figures -------------------------------------------------------------------------------
    pl.setup()
    make_examples(P, summ, diags, rows_e, yrs_e, pre, post, sigma, seed, n)
    make_betti(P, curves, pre, post, len(an_rows), years_all, an_rows)
    make_shift(P, tab, pre, post, years_all)
    print(f"done in {time.time() - t0:.0f}s")
    print(tab[["test", "family", "feature", "contrast", "obs", "p_year", "p_game", "p_holm"]].round(4).to_string(index=False))


def run_energy(cfg, P, summ, diags, rows_e, yrs_e, years_all, pre, post, T, n, sigma, per_era, workers, seed, t0):
    """Primary energy test (with per-type tests) and the sigma / boundary sensitivity runs."""
    c3, eras = cfg["p3"], cfg["eras"]
    rng = rng_for(seed, "p3", "energy_perm")
    main_e = energy_suite(diags, rows_e, yrs_e, pre, post, workers, c3["n_perm_energy"], rng)
    main_e.pop("_D", None)
    print(f"energy main: E = {main_e['sum']['E']:.4f}, p_year = {main_e['sum']['p_year']:.4f}, "
          f"p_game = {main_e['sum']['p_game']:.4f} ({time.time() - t0:.0f}s)")
    sens = {}
    bd = load_boards(P.processed, n)
    assert (bd["game_id"].to_numpy() == summ["game_id"].to_numpy()).all()
    for s in c3["sigmas"]:
        if s == sigma:
            continue
        dg = [diagrams(f) for f in phi(boards_from_blobs(bd["board"].iloc[rows_e]), s)]
        rng = rng_for(seed, "p3", "energy_perm", s)
        r = energy_suite(dg, np.arange(len(rows_e)), yrs_e, pre, post, workers, 0, rng, per_type=False)
        sens[f"sigma_{s:g}"] = r["sum"]
        print(f"energy sigma={s}: E = {r['sum']['E']:.4f}, p_year = {r['sum']['p_year']:.4f}")
    for b in cfg["boundaries"]:
        if b == eras["post_start"]:
            continue
        post_b = list(range(b, T + 1))
        rng = rng_for(seed, "p3", "energy_sample", b)
        rows_b = energy_sample(summ, pre, post_b, per_era, rng)
        r = energy_suite(diags, rows_b, years_all[rows_b], pre, post_b, workers, 0, rng, per_type=False)
        sens[f"boundary_{b}"] = r["sum"]
        print(f"energy boundary={b}: E = {r['sum']['E']:.4f}, p_year = {r['sum']['p_year']:.4f}")
    return main_e, sens


def make_examples(P, summ, diags, rows_e, yrs_e, pre, post, sigma, seed, n):
    from matplotlib.colors import TwoSlopeNorm

    rng = rng_for(seed, "p3", "examples")
    i_pre = int(rng.choice(rows_e[np.isin(yrs_e, pre)]))
    i_post = int(rng.choice(rows_e[np.isin(yrs_e, post)]))
    bd = load_boards(P.processed, n)
    fig, axes = pl.plt.subplots(2, 3, figsize=(7.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    for r, (i, era) in enumerate(((i_pre, "pre"), (i_post, "post"))):
        b = boards_from_blobs([bd["board"].iloc[i]])[0]
        f = phi(b[None], sigma)[0]
        lim = np.abs(f).max()
        ax = axes[r, 0]
        im = ax.imshow(f, cmap=pl.DIV_CMAP, norm=TwoSlopeNorm(0, -lim, lim))
        rr, cc = np.divmod(np.arange(361), 19)
        ax.scatter(cc[b == 1], rr[b == 1], s=10, c=pl.INK, lw=0)
        ax.scatter(cc[b == -1], rr[b == -1], s=10, c="white", edgecolors=pl.INK2, linewidths=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{era.capitalize()}-AI game ({int(summ['year'].iloc[i])}), move {n}", loc="left", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6.5)
        cb.set_label("φ  (+ Black, − White)", fontsize=7, color=pl.INK2)
        for c_, (ftype, ttl) in enumerate((("phi", "Sublevels of φ (White areas)"), ("neg", "Sublevels of −φ (Black areas)")), 1):
            ax = axes[r, c_]
            allv = []
            for dim, mk, col in ((0, "o", pl.INK), (1, "^", pl.AQUA)):
                bars, ess = diags[i][f"{ftype}_H{dim}"]
                allv.append(bars)
                ax.scatter(bars[~ess, 0], bars[~ess, 1], s=16, marker=mk, c=col, lw=0, label=f"H{dim}")
                if ess.any():
                    ax.scatter(bars[ess, 0], bars[ess, 1], s=26, marker=mk, facecolors="none", edgecolors=col,
                               label=f"H{dim} essential (clipped)")
            v = np.concatenate(allv)
            pad = 0.06 * (v.max() - v.min())
            lo_, hi_ = v.min() - pad, v.max() + pad
            ax.plot([lo_, hi_], [lo_, hi_], color=pl.AXIS, lw=0.8)
            ax.set_xlim(lo_, hi_)
            ax.set_ylim(lo_, hi_)
            ax.set_title(ttl, loc="left", fontsize=8)
            ax.set_xlabel("Birth", fontsize=7.5)
            ax.set_ylabel("Death", fontsize=7.5)
            ax.tick_params(labelsize=6.5)
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.55, -0.02))
    fig.suptitle(f"Influence map φ (σ = {sigma:g}) and cubical persistence diagrams: two example games",
                 x=0.01, ha="left", fontsize=9.5, color=pl.INK)
    fig.text(0.01, -0.06, "Stones: black dots = Black, white dots = White. Diagram points above the diagonal; far from "
                          "the diagonal = persistent component (H0) or enclosed region (H1). N = 2 games (one per era).",
             fontsize=7, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    pl.save(fig, "fig_p3_examples", P.figures)


def make_betti(P, curves, pre, post, n_games, years_all, an_rows):
    fig, axes = pl.plt.subplots(2, 4, figsize=(7.6, 4.6), sharex="col", gridspec_kw={"height_ratios": [1.25, 1]})
    names = {"phi_H0": "φ, H0\n(White areas)", "phi_H1": "φ, H1\n(White-enclosed)",
             "neg_H0": "−φ, H0\n(Black areas)", "neg_H1": "−φ, H1\n(Black-enclosed)"}
    for j, key in enumerate(KEYS):
        c = curves[key]
        ax = axes[0, j]
        for e, colr, lab in (("pre", pl.BLUE, f"Pre-AI {pre[0]}–{pre[-1]}"), ("post", pl.ORANGE, f"Post-AI {post[0]}–{post[-1]}")):
            ax.fill_between(c["grid"], c[f"{e}_lo"], c[f"{e}_hi"], color=colr, alpha=0.22, lw=0)
            ax.plot(c["grid"], c[e], color=colr, lw=1.4, label=lab)
        ax.set_title(names[key], loc="left", fontsize=8)
        ax.tick_params(labelsize=6.5)
        ax2 = axes[1, j]
        ax2.fill_between(c["grid"], c["diff_lo"], c["diff_hi"], color=pl.INK2, alpha=0.25, lw=0)
        ax2.plot(c["grid"], c["post"] - c["pre"], color=pl.INK, lw=1.3)
        ax2.axhline(0, color=pl.AXIS, lw=0.8)
        ptxt = "p < 0.001" if c["p_holm"] < 0.001 else f"p = {c['p_holm']:.3f}"
        ax2.set_title(f"L² {c['L2']:.3f}, Holm {ptxt}", loc="left", fontsize=6.6, color=pl.INK2)
        ax2.set_xlabel("Filtration value t", fontsize=7.5)
        ax2.tick_params(labelsize=6.5)
    axes[0, 0].set_ylabel("Mean Betti number", fontsize=7.5)
    axes[1, 0].set_ylabel("Post − pre", fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=7.5, bbox_to_anchor=(0.99, 0.99))
    yy = years_all[an_rows]
    fig.suptitle("Mean Betti curves of the move-100 influence map by era", x=0.01, y=0.995, ha="left", fontsize=9.5,
                 color=pl.INK)
    fig.text(0.01, -0.06, f"N = {int(np.isin(yy, pre).sum()):,} pre-AI and {int(np.isin(yy, post).sum()):,} post-AI games "
                          f"(all games reaching move 100). Era curve = mean of yearly mean curves; band: 95% bootstrap "
                          f"over years (bottom: band for the difference); p: exact year-label permutation test of the L² distance.",
             fontsize=7, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    pl.save(fig, "fig_p3_betti_curves", P.figures)


def make_shift(P, tab, pre, post, years_all):
    t = tab[tab.test == "summary"].copy()
    t = t[t.family == "F_A"].iloc[::-1].reset_index(drop=True)
    nice = {"total": "total persistence", "entropy": "persistence entropy", "count_tau0.5": "# bars > 0.5"}
    labels = []
    for f in t.feature:
        parts = f.split("_")
        ft = "φ" if parts[0] == "phi" else "−φ"
        labels.append(f"{ft} {parts[1]}: {nice['_'.join(parts[2:])]}")
    fig, ax = pl.plt.subplots(figsize=(6.4, 4.6))
    y = np.arange(len(t))
    sd = (t.obs / t.std_effect).to_numpy()
    lo, hi = (t.lo / sd).to_numpy(), (t.hi / sd).to_numpy()
    sig = (t.p_holm < 0.05).to_numpy()
    ax.hlines(y, lo, hi, color=pl.INK2, lw=1.4)
    ax.scatter(t.std_effect[sig], y[sig], s=34, c=pl.INK, zorder=3, label="Holm p < 0.05")
    ax.scatter(t.std_effect[~sig], y[~sig], s=34, facecolors="white", edgecolors=pl.INK, zorder=3, label="not significant")
    ax.axvline(0, color=pl.AXIS, lw=0.9)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlabel("Post − pre difference of yearly means, in game-level SD units (95% CI over years)", fontsize=8)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title("Shift of persistence summaries at move 100 (12 tests, Holm-corrected)", loc="left", fontsize=9.5)
    n_pre, n_post = int(t.n_pre.iloc[0]), int(t.n_post.iloc[0])
    fig.text(0.01, -0.02, f"N = {n_pre:,} pre-AI and {n_post:,} post-AI games; p from the exact year-label permutation "
                          f"test of yearly means.", fontsize=7, color=pl.INK2)
    fig.tight_layout()
    pl.save(fig, "fig_p3_summary_shift", P.figures)


if __name__ == "__main__":
    sys.exit(main())
