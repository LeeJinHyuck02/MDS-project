"""Post-hoc P3 at every move n of P4, not only n = 100 (added 2026-12-06, design fixed before running).

This script runs the same year-level tests as P3 at n in p4.moves:
  F_A  12 persistence summaries: era difference of year means, exact year permutation p (3,003 relabelings),
       Holm over the 12 within each n, standardised effect = difference / SD over the pre + post games.
  F_B  4 Betti curves: L2 distance of era-mean curves of the year-mean curves, exact year permutation p,
       Holm over the 4 within each n. The relative distance L2 / ||pre mean curve||_2 is comparable across n.
No energy test (8 minutes per run and unstable with 300 games per era, see P3).
Games: every pre / post game with >= 150 moves (the P4 set), so every n uses the same games.
Check: n = 100 on P3's own set (every game reaching move 100) must reproduce table_p3_tests.csv.

Outputs
  <tables>/table_p3_by_move.csv
  <figures>/fig_p3_by_move
  <results>/p3_by_move.json
"""
from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.config import cli, rng_for, write_json
from goera.sample import last_complete_year
from goera.stats import holm, year_perm_p
from goera.tda import KEYS, betti_curves, betti_grid, diagrams_cached

FA = [f"{k}_{s}" for k in KEYS for s in ("total", "entropy", "count_tau0.5")]
LABEL = {"phi_H0": "φ H0", "phi_H1": "φ H1", "neg_H0": "−φ H0", "neg_H1": "−φ H1",
         "total": "total persistence", "entropy": "persistence entropy", "count_tau0.5": "bars > 0.5"}


def run_tests(summ: pd.DataFrame, diags: list, rows: np.ndarray, pre, post, grid_rng, q, m) -> list[dict]:
    years = summ["year"].to_numpy().astype(int)[rows]
    s = summ.iloc[rows]
    out = []
    Ypre = s.groupby("year")[FA].mean().reindex(pre).to_numpy()
    Ypost = s.groupby("year")[FA].mean().reindex(post).to_numpy()
    d = Ypost.mean(0) - Ypre.mean(0)
    p = year_perm_p(Ypre, Ypost)
    ph = holm(p)
    sd = s[FA].std().to_numpy()
    for j, c in enumerate(FA):
        out.append(dict(test="summary", feature=c, obs=d[j], std_effect=d[j] / sd[j] if sd[j] > 0 else np.nan,
                        p_year=p[j], p_holm=ph[j]))
    gsel = grid_rng.choice(rows.size, size=min(5000, rows.size), replace=False)
    sub = [diags[i] for i in rows]
    grids = {f: betti_grid([sub[i] for i in gsel], f, q, m) for f in ("phi", "neg")}
    yrs = list(pre) + list(post)
    fb = []
    for key in KEYS:
        grid = grids[key.split("_")[0]]
        C = betti_curves(sub, key, grid)
        Yc = np.stack([C[years == y].mean(0) for y in yrs])
        dt = grid[1] - grid[0]
        A, B = Yc[: len(pre)], Yc[len(pre):]
        obs = float(np.sqrt(((B.mean(0) - A.mean(0)) ** 2).sum() * dt))
        ref = float(np.sqrt((A.mean(0) ** 2).sum() * dt))
        tot = Yc.sum(0)
        vals = []
        for combo in itertools.combinations(range(len(yrs)), len(pre)):
            s_pre = Yc[list(combo)].sum(0)
            dm = (tot - s_pre) / len(post) - s_pre / len(pre)
            vals.append(np.sqrt((dm ** 2).sum() * dt))
        fb.append(dict(test="betti_L2", feature=key, obs=obs, rel_L2=obs / ref if ref > 0 else np.nan,
                       p_year=float((np.asarray(vals) >= obs - 1e-12).mean())))
    for r, h in zip(fb, holm([r["p_year"] for r in fb])):
        r["p_holm"] = h
    return out + fb


def main() -> None:
    cfg, ns = cli(__doc__, [(("--fig-only",), dict(action="store_true", help="redraw from the saved table"))])
    P, c3, c4, eras, smp = cfg.paths, cfg["p3"], cfg["p4"], cfg["eras"], cfg["sampling"]
    t0 = time.time()
    moves, sigma, taus = c4["moves"], c3["sigma"], c3["taus"]
    if ns.fig_only:
        pl.setup()
        tab = pd.read_csv(P.tables / "table_p3_by_move.csv")
        make_fig(P, tab[tab.games == "ge150"], moves)
        return
    counts = pd.read_parquet(P.processed / "prefixes.parquet", columns=["year"])["year"].value_counts().sort_index()
    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))
    g = pd.read_parquet(P.processed / "games.parquet", columns=["game_id", "n_moves"]).set_index("game_id")
    q, m = tuple(c3["betti_quantiles"]), c3["n_thresholds"]

    rows_out = []
    for n in moves:
        summ, diags = diagrams_cached(P, n, sigma, taus, cfg.workers, cfg.force)
        yrs = summ["year"].to_numpy().astype(int)
        nm = g.loc[summ["game_id"], "n_moves"].to_numpy()
        sets = {"ge150": np.flatnonzero(np.isin(yrs, pre + post) & (nm >= c4["min_moves"]))}
        if n == c3["n"]:
            sets["p3_set"] = np.flatnonzero(np.isin(yrs, pre + post))
        for name, rows in sets.items():
            res = run_tests(summ, diags, rows, pre, post, rng_for(cfg.seed, "p3_by_move", "grid", n, name), q, m)
            for r in res:
                r.update(n=n, games=name, n_pre=int(np.isin(yrs[rows], pre).sum()),
                         n_post=int(np.isin(yrs[rows], post).sum()))
            rows_out.extend(res)
        print(f"n = {n}: {len(sets['ge150']):,} games ({time.time() - t0:.0f}s)", flush=True)
    tab = pd.DataFrame(rows_out)
    tab.to_csv(P.tables / "table_p3_by_move.csv", index=False)

    # check against P3 at n = 100 on P3's own game set (summaries: same year means and permutation)
    ref = pd.read_csv(P.tables / "table_p3_tests.csv")
    ref = ref[(ref.test == "summary") & (ref.family == "F_A") & (ref.contrast == f"boundary_{eras['post_start']}")]
    mine = tab[(tab.games == "p3_set") & (tab.test == "summary")].set_index("feature")
    gap = float(np.max(np.abs(mine.loc[ref.feature, "obs"].to_numpy() - ref.obs.to_numpy())))
    if gap > 1e-9:
        raise RuntimeError(f"n = 100 summaries do not reproduce table_p3_tests.csv (max gap {gap:.3g})")
    print("check: n = 100 summaries reproduce table_p3_tests.csv")

    main_set = tab[tab.games == "ge150"]
    summary = {}
    for n, t in main_set.groupby("n"):
        s, b = t[t.test == "summary"], t[t.test == "betti_L2"]
        summary[int(n)] = dict(
            n_summaries_holm=int((s.p_holm < 0.05).sum()), n_betti_holm=int((b.p_holm < 0.05).sum()),
            max_abs_std_effect=float(s.std_effect.abs().max()),
            phi_H1_total_std_effect=float(s.set_index("feature").loc["phi_H1_total", "std_effect"]),
            betti_rel_L2={r.feature: float(r.rel_L2) for r in b.itertuples()})
    write_json({"moves": moves, "games": "pre/post games with >= 150 moves", "sigma": sigma, "by_move": summary,
                "seconds": round(time.time() - t0, 1)}, P.results / "p3_by_move.json")
    pl.setup()
    make_fig(P, main_set, moves)
    print(main_set[["n", "test", "feature", "std_effect", "rel_L2", "p_year", "p_holm"]].round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


def make_fig(P, tab, moves):
    fig, (ax, ax2) = pl.plt.subplots(1, 2, figsize=(7.8, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    s = tab[tab.test == "summary"]
    Z = s.pivot(index="feature", columns="n", values="std_effect").reindex(FA)[moves].to_numpy()
    S = s.pivot(index="feature", columns="n", values="p_holm").reindex(FA)[moves].to_numpy() < 0.05
    lim = float(np.ceil(np.nanmax(np.abs(Z)) * 10) / 10)
    im = ax.imshow(Z, cmap=pl.DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, f"{Z[i, j]:+.2f}", ha="center", va="center", fontsize=6.2,
                    color="white" if abs(Z[i, j]) > 0.6 * lim else pl.INK,
                    fontweight="bold" if S[i, j] else "normal")
    ax.set_xticks(range(len(moves)), [str(n) for n in moves], fontsize=7)
    ax.set_yticks(range(len(FA)), [f"{LABEL['_'.join(c.split('_')[:2])]} {LABEL['_'.join(c.split('_')[2:])]}"
                                   for c in FA], fontsize=6.8)
    ax.set_xlabel("Move n")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("post − pre (SD)", color=pl.INK2, fontsize=7.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=pl.INK2)
    ax.set_title("Persistence summaries: era shift (bold = Holm p < 0.05)", loc="left", fontsize=8.5)

    b = tab[tab.test == "betti_L2"]
    styles = {"phi_H0": ("-", "o"), "phi_H1": ("-", "s"), "neg_H0": ("--", "o"), "neg_H1": ("--", "s")}
    xs = np.arange(len(moves))
    for key in KEYS:
        t = b[b.feature == key].set_index("n").loc[moves]
        ls, mk = styles[key]
        col = pl.INK if key.endswith("H1") else pl.INK2
        sig = (t.p_holm < 0.05).to_numpy()
        ax2.plot(xs, t.rel_L2, color=col, ls=ls, lw=1.3, marker=mk, ms=5, label=LABEL[key],
                 markerfacecolor=col)
        if (~sig).any():
            ax2.scatter(xs[~sig], t.rel_L2[~sig], marker=mk, s=26, facecolors="white", edgecolors=col, zorder=3)
    all_sig = bool((b.p_holm < 0.05).all())
    ax2.set_xticks(range(len(moves)), [str(n) for n in moves], fontsize=7)
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("Move n")
    ax2.set_ylabel("‖post − pre‖ / ‖pre‖ of mean Betti curve")
    ax2.legend(fontsize=7, loc="upper right", title="Betti curve", title_fontsize=7)
    ax2.set_title("Betti curves: relative era distance\n" + ("(every point Holm p < 0.05)" if all_sig else
                  "(filled = Holm p < 0.05, hollow = not)"), loc="left", fontsize=8.5)
    n_pre, n_post = int(tab.n_pre.iloc[0]), int(tab.n_post.iloc[0])
    fig.suptitle("Where does the topology of the influence map change? Persistence tests at every move n",
                 x=0.01, ha="left", fontsize=9.5, color=pl.INK)
    fig.text(0.01, -0.04, f"Same games at every n: {n_pre:,} pre-AI (2010–2015) and {n_post:,} post-AI (2018–2025) "
                          f"games of ≥ 150 moves; σ = 1.5. Year-level tests: era difference of year means, exact "
                          f"permutation over 3,003 year relabelings, Holm within each n.", fontsize=7, color=pl.INK2,
             wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    pl.save(fig, "fig_p3_by_move", P.figures)


if __name__ == "__main__":
    sys.exit(main())
