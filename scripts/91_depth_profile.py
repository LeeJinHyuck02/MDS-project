"""Synthesis figure: how large is the era difference at each stage of the game?

Four measures from P1-P4 on one shared axis, the move number (log scale). Each panel keeps its own
y-axis, because the measures have different units; the shared x-axis shows where each one is large.
  A  P1   excess JS divergence between the pooled pre- and post-AI k-move distributions from the exact
          permutation test of 11_p1_checks.py (k = 1..5, the reliable depths)
  B  P4   era-classification AUC of the AI contrast (2013-15 vs 2018-20) at move n, with the range of the
          20 placebo contrasts (same design without an AI boundary; 45_p4_placebo.py)
  C  P3   standardised era shift of the persistence summaries at move n (31_p3_by_move.py)
  D  P2b  relative change of the 3x3 local-pattern entropy per move window

Reads the tables written by 11, 21, 31 and 45. Output: <figures>/fig_depth_profile
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.config import cli

WINDOWS = {"1–30": (1, 30), "31–80": (31, 80), "81–150": (81, 150), "151–250": (151, 250)}


def main() -> None:
    cfg, _ = cli(__doc__)
    P = cfg.paths
    tb = P.tables
    jx = pd.read_csv(tb / "table_p1_js_exact.csv")  # exact test of 11_p1_checks.py, 20 subsamples
    jx["excess"] = jx.js_obs - jx.js_null_mean
    js = (jx[jx.k <= 5].groupby("k").excess.agg(["median", "min", "max"]).reset_index())
    plc = pd.read_csv(tb / "table_p4_placebo_test.csv")
    plc = plc[plc.features == "F2+F3"]
    p3 = pd.read_csv(tb / "table_p3_by_move.csv")
    p3 = p3[(p3.games == "ge150") & (p3.test == "summary")]
    p2 = pd.read_csv(tb / "table_p2b_fits.csv")
    h = p2[p2.metric == "H_mm"]
    pre = h[(h.era == "pre") & h.contrast.isna()].set_index("window")["est"]
    dd = h[(h.era == "post-pre") & (h.contrast == "boundary_2018")].set_index("window")
    dlt = dd["est"]
    m = json.loads((P.results / "p4_placebo.json").read_text(encoding="utf-8"))["design"]["games_per_year"]
    n_games = int(p3.n_pre.iloc[0] + p3.n_post.iloc[0])

    pl.setup()
    fig, axes = pl.plt.subplots(4, 1, figsize=(7.0, 8.4), sharex=True)
    for ax in axes:
        ax.set_xscale("log")
        ax.axvspan(1, 30, color=pl.NEUTRAL, lw=0, zorder=0)
    a, b, c, d = axes

    a.plot(js.k, js["median"], color=pl.INK, marker="o", ms=5)
    a.fill_between(js.k, js["min"], js["max"], color=pl.INK, alpha=0.12, lw=0)
    a.axhline(0, color=pl.AXIS, lw=0.9)
    a.set_ylabel("excess JS\n(bits)")
    a.set_title("A. Opening sequences: shift of the k-move distribution between the eras (exact test)",
                loc="left", fontsize=8.5)

    for model, col, mk, ls in (("RF", pl.INK, "s", "-"), ("LR", pl.INK2, "o", "--")):
        t = plc[plc.model == model].sort_values("pos")
        b.plot(t.pos, t.auc_ai - t.placebo_max, color=col, marker=mk, ms=5, ls=ls,
               label={"RF": "Random forest", "LR": "Logistic regression"}[model])
    b.axhline(0, color=pl.AXIS, lw=0.9)
    b.set_ylabel("AUC above the\nlargest placebo")
    b.legend(fontsize=6.8, loc="upper right")
    b.set_title("B. Board at move n: era-classification AUC of the AI contrast minus the largest of 20 placebos",
                loc="left", fontsize=8.5)

    piv = p3.pivot(index="n", columns="feature", values="std_effect")
    c.plot(piv.index, piv.abs().max(axis=1), color=pl.INK2, marker="o", ms=4, ls="--",
           label="largest of the 12 summaries")
    c.plot(piv.index, piv["phi_H1_total"].abs(), color=pl.INK, marker="s", ms=5,
           label="φ H1 total persistence (enclosed regions; a decrease)")
    c.axhline(0, color=pl.AXIS, lw=0.9)
    c.set_ylabel("|post − pre| (SD)")
    c.legend(fontsize=6.8, loc="upper right")
    c.set_title("C. Influence-map topology at move n: size of the era shift of persistence summaries", loc="left",
                fontsize=8.5)

    for w, (lo, hi) in WINDOWS.items():
        v = 100 * dlt[w] / pre[w]
        d.hlines(v, lo, hi, color=pl.INK, lw=2.4)
        d.text(np.sqrt(lo * hi), v + (0.35 if v > 0 else -0.35), f"{v:+.1f}%", ha="center",
               va="bottom" if v > 0 else "top", fontsize=7, color=pl.INK2)
    d.axhline(0, color=pl.AXIS, lw=0.9)
    d.set_ylim(-2.4, 4.2)
    d.set_ylabel("Δ entropy / pre\n(%)")
    d.set_title("D. Local 3×3 shape of each move: change of pattern entropy per move window", loc="left",
                fontsize=8.5)
    d.set_xlim(0.9, 260)
    ticks = [1, 2, 3, 5, 10, 20, 30, 50, 100, 150, 250]
    d.set_xticks(ticks, [str(t) for t in ticks])
    d.minorticks_off()
    d.set_xlabel("Move number (log scale); grey band = first 30 moves")
    fig.suptitle("Where in the game did the post-AI era differ? Four measures on one move axis",
                 x=0.01, ha="left", fontsize=10, color=pl.INK)
    fig.text(0.01, -0.02, "A: JS divergence between the pooled pre- and post-AI k-move distributions (1,032 games per "
                          "year) minus its mean over the 3,003 year relabelings; median and range over 20 subsamples "
                          "(k ≤ 5, the reliable depths). B: two 3-year blocks 5 "
                          f"years apart, {m} games per year; placebos = 20 contrasts without an AI boundary. C: same {n_games:,} "
                          f"games of ≥ 150 moves at every n. D: equal token counts per era and window; all four "
                          f"changes p ≤ {dd.p_perm.max():.4f} (year permutation).", fontsize=6.8, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    pl.save(fig, "fig_depth_profile", P.figures)
    print("fig_depth_profile written")


if __name__ == "__main__":
    sys.exit(main())
