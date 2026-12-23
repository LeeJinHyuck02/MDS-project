"""P4: where in the game is the era most recognisable? Era classification by move n (H4).

Outputs
  <tables>/table_p4_cv.csv              one row per (feature set, model, n or k, repeat, fold): test AUC
  <tables>/table_p4_auc.csv             mean AUC with Nadeau-Bengio corrected 95% intervals
  <tables>/table_p4_importance.csv      group permutation importance (AUC drop) per fold
  <tables>/table_p4_feature_shift.csv   standardised post - pre mean difference of every feature, per n
  <figures>/fig_p4_auc_by_move, fig_p4_importance
  <results>/p4.json
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from goera import plotting as pl
from goera.classify import (crossfit_llr, cv_splits, fit_auc, group_importance, make_cohort, make_model,
                            nb_interval)
from goera.config import cli, rng_for, write_json
from goera.features import FEATURE_COLS, GROUPS, features_cached
from goera.sample import last_complete_year

MODELS = ("LR", "RF")
MODEL_NAMES = {"LR": "Logistic regression", "RF": "Random forest"}


def auc_table(cv: pd.DataFrame, ratio: float) -> pd.DataFrame:
    rows = []
    for (fs, model, pos), g in cv.groupby(["features", "model", "pos"], sort=False):
        m, lo, hi, _ = nb_interval(g["auc"].to_numpy(), ratio)
        rows.append(dict(features=fs, model=model, pos=pos, auc=m, lo=lo, hi=hi, sd_folds=g["auc"].std(),
                         n_folds=len(g)))
    return pd.DataFrame(rows)


def verdict_for(cv: pd.DataFrame, model: str, ratio: float) -> dict:
    A = cv[(cv.features == "F2+F3") & (cv.model == model)].pivot(index=["repeat", "fold"], columns="pos", values="auc")
    means = A.mean()
    n_best, n_min = int(means.idxmax()), int(means.idxmin())
    m, lo, hi, p = nb_interval(A[n_best].to_numpy() - 0.5, ratio)
    dm, dlo, dhi, dp = nb_interval(A[n_best].to_numpy() - A[n_min].to_numpy(), ratio)
    return dict(peak_move=n_best, min_move=n_min, auc_by_move={int(k): float(v) for k, v in means.items()},
                auc_peak=float(means[n_best]), auc_peak_ci=[0.5 + lo, 0.5 + hi], p_above_chance=p,
                peak_minus_min=dm, peak_minus_min_ci=[dlo, dhi], p_peak_vs_min=dp,
                above_chance=bool(lo > 0), peak_differs=bool(dlo > 0 or dhi < 0))


def main() -> None:
    cfg, ns = cli(__doc__, [(("--fig-only",), dict(action="store_true", help="redraw from the saved tables"))])
    P, c4, c3, eras, smp = cfg.paths, cfg["p4"], cfg["p3"], cfg["eras"], cfg["sampling"]
    t0 = time.time()
    seed, workers = cfg.seed, cfg.workers
    moves, sigma, taus, eps = c4["moves"], c3["sigma"], c3["taus"], c4["phi_eps"]
    counts = pd.read_parquet(P.processed / "prefixes.parquet", columns=["year"])["year"].value_counts().sort_index()
    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))

    if ns.fig_only:  # same cohort and folds as the full run, AUCs from the saved tables
        f0 = features_cached(P, moves[0], sigma, taus, eps, workers, (pre[0], T), c4["min_moves"], False)
        elig = f0[["game_id", "year"]]
        coh, _ = make_cohort(elig[elig.year.isin(pre + post)].reset_index(drop=True), pre, post,
                             rng_for(seed, "p4", "cohort"))
        splits = cv_splits(coh["year"].to_numpy(), c4["n_splits"], c4["n_repeats"], seed)
        ratio = 1.0 / (c4["n_splits"] - 1)
        cv = pd.read_csv(P.tables / "table_p4_cv.csv")
        at = auc_table(cv, ratio)
        v = {m: verdict_for(cv, m, ratio) for m in MODELS}
        pl.setup()
        make_auc_fig(P, at, v, coh, splits, c4["prefix_k"])
        make_importance_fig(P, pd.read_csv(P.tables / "table_p4_importance.csv"), coh)
        print("figures redrawn")
        return

    # ---- features (cached for every eligible game of 2010..T, so robustness runs can reuse them)
    feats = {}
    for n in moves:
        feats[n] = features_cached(P, n, sigma, taus, eps, workers, (pre[0], T), c4["min_moves"], cfg.force)
        print(f"features n = {n}: {len(feats[n]):,} games ({time.time() - t0:.0f}s)")
    gid = feats[moves[0]]["game_id"].to_numpy()
    assert all((f["game_id"].to_numpy() == gid).all() for f in feats.values())

    elig = feats[moves[0]][["game_id", "year"]]
    coh, per_year = make_cohort(elig[elig.year.isin(pre + post)].reset_index(drop=True), pre, post,
                                rng_for(seed, "p4", "cohort"))
    y, years = coh["label"].to_numpy(), coh["year"].to_numpy()
    print(f"cohort: {per_year} games per pre year, {(y == 0).sum():,} pre / {(y == 1).sum():,} post")
    splits = cv_splits(years, c4["n_splits"], c4["n_repeats"], seed)
    ratio = 1.0 / (c4["n_splits"] - 1)  # n_test / n_train
    trees = c4["rf_trees"]

    # ---- F2 + F3 by move n
    rows = []
    X_by_n = {}
    for n in moves:
        X = feats[n].set_index("game_id").loc[coh["game_id"], FEATURE_COLS].to_numpy(dtype=float)
        X_by_n[n] = X
        for model in MODELS:
            for rep, fold, tr, te in splits:
                auc, _ = fit_auc(model, X, y, tr, te, seed + 1000 * rep + fold, trees)
                rows.append(dict(features="F2+F3", model=model, pos=n, repeat=rep, fold=fold, auc=auc,
                                 n_train=len(tr), n_test=len(te)))
        last = pd.DataFrame(rows[-2 * len(splits):]).groupby("model").auc.mean()
        print(f"n = {n:>3}: AUC LR {last['LR']:.3f}, RF {last['RF']:.3f} ({time.time() - t0:.0f}s)")

    # ---- F1: opening prefixes (cross-fitted LLR), separate model; single-k LLR AUC as description
    K = c4["prefix_k"]
    pcols = [f"p{k:02d}" for k in range(1, K + 1)]
    ids = (pd.read_parquet(P.processed / "prefixes.parquet", columns=["game_id"] + pcols)
           .set_index("game_id").loc[coh["game_id"], pcols].to_numpy())
    for rep, fold, tr, te in splits:
        Xtr, Xte = crossfit_llr(ids, y, years, tr, te, c4["prefix_alpha"], 5, seed + 1000 * rep + fold)
        m = make_model("LR", seed).fit(Xtr, y[tr])
        rows.append(dict(features="F1", model="LR", pos=K, repeat=rep, fold=fold,
                         auc=roc_auc_score(y[te], m.predict_proba(Xte)[:, 1]), n_train=len(tr), n_test=len(te)))
        for k in range(K):
            rows.append(dict(features="F1 single k", model="LLR", pos=k + 1, repeat=rep, fold=fold,
                             auc=roc_auc_score(y[te], Xte[:, k]), n_train=len(tr), n_test=len(te)))
    cv = pd.DataFrame(rows)
    cv.to_csv(P.tables / "table_p4_cv.csv", index=False)
    at = auc_table(cv, ratio)
    at.to_csv(P.tables / "table_p4_auc.csv", index=False)
    f1 = at[at.features == "F1"].iloc[0]
    print(f"F1 (prefix LLR, k <= {K}): AUC {f1.auc:.3f} [{f1.lo:.3f}, {f1.hi:.3f}] ({time.time() - t0:.0f}s)")

    # ---- H4 verdict (pre-registered rule, see README.md)
    v = {m: verdict_for(cv, m, ratio) for m in MODELS}
    ok = [v[m]["above_chance"] and v[m]["peak_differs"] and v[m]["peak_minus_min"] > 0 for m in MODELS]
    verdict = "supported" if all(ok) else ("mixed" if any(ok) else "rejected")
    for m in MODELS:
        print(f"{m}: peak n = {v[m]['peak_move']} (AUC {v[m]['auc_peak']:.3f}), min n = {v[m]['min_move']}, "
              f"peak - min = {v[m]['peak_minus_min']:.3f} {np.round(v[m]['peak_minus_min_ci'], 3)}")
    print(f"H4: {verdict}")

    # ---- group permutation importance at each model's peak n and at n = 100 (first repeat)
    groups_idx = {g: [FEATURE_COLS.index(c) for c in cols] for g, cols in GROUPS.items()}
    imp_rows = []
    for model in MODELS:
        for n in sorted({v[model]["peak_move"], 100}):
            X = X_by_n[n]
            for rep, fold, tr, te in splits:
                if rep != 0:
                    continue
                auc, fitted = fit_auc(model, X, y, tr, te, seed + 1000 * rep + fold, trees)
                rng = rng_for(seed, "p4", "importance", model, n, fold)
                drops = group_importance(fitted, X[te], y[te], groups_idx, c4["importance_repeats"], rng)
                for g, d in drops.items():
                    imp_rows.append(dict(model=model, n=n, fold=fold, group=g, auc=auc, drop=float(d.mean()),
                                         drop_sd_repeats=float(d.std(ddof=1))))
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(P.tables / "table_p4_importance.csv", index=False)
    print(f"importance done ({time.time() - t0:.0f}s)")

    # ---- descriptive: which features moved (standardised mean difference in the cohort)
    shift = []
    grp_of = {c: g for g, cols in GROUPS.items() for c in cols}
    for n in moves:
        X = X_by_n[n]
        a, b = X[y == 0], X[y == 1]
        sd = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
        for j, c in enumerate(FEATURE_COLS):
            shift.append(dict(n=n, feature=c, group=grp_of[c], mean_pre=a[:, j].mean(), mean_post=b[:, j].mean(),
                              std_diff=(b[:, j].mean() - a[:, j].mean()) / sd[j] if sd[j] > 0 else np.nan))
    shift = pd.DataFrame(shift)
    shift.to_csv(P.tables / "table_p4_feature_shift.csv", index=False)

    imp_summary = (imp.groupby(["model", "n", "group"]).drop.agg(["mean", "std"]).reset_index()
                   .sort_values(["model", "n", "mean"], ascending=[True, True, False]))
    write_json({
        "verdict": verdict, "T": T, "per_year_pre": per_year, "n_pre": int((y == 0).sum()), "n_post": int((y == 1).sum()),
        "min_moves": c4["min_moves"], "cv": f"{c4['n_splits']}-fold x {c4['n_repeats']} repeats, stratified by year",
        "auc_by_move": v["RF"]["auc_by_move"], "peak_move": v["RF"]["peak_move"],
        "models": v,
        "F1": {"auc": float(f1.auc), "ci": [float(f1.lo), float(f1.hi)], "k_max": K,
               "single_k_auc": {int(r.pos): float(r.auc) for r in at[at.features == "F1 single k"].itertuples()}},
        "importance": {f"{m}_n{n}": {r.group: [float(r["mean"]), float(r["std"])] for _, r in g.iterrows()}
                       for (m, n), g in imp_summary.groupby(["model", "n"])},
        "seconds": round(time.time() - t0, 1),
    }, P.results / "p4.json")

    pl.setup()
    make_auc_fig(P, at, v, coh, splits, K)
    make_importance_fig(P, imp, coh)
    print(f"done in {time.time() - t0:.0f}s")
    print(at.round(3).to_string(index=False))


def make_auc_fig(P, at, v, coh, splits, K):
    fig, (ax, ax2) = pl.plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    styles = {"LR": dict(color=pl.INK, marker="o", ls="-"), "RF": dict(color=pl.INK2, marker="s", ls="--")}
    for model in MODELS:
        t = at[(at.features == "F2+F3") & (at.model == model)].sort_values("pos")
        st = styles[model]
        ax.fill_between(t.pos, t.lo, t.hi, color=st["color"], alpha=0.13, lw=0)
        pk = v[model]["peak_move"]
        ax.plot(t.pos, t.auc, color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, lw=1.6,
                label=f"{MODEL_NAMES[model]} (peak n = {pk}, AUC {v[model]['auc_peak']:.3f})")
        ax.scatter([pk], [v[model]["auc_peak"]], s=140, facecolors="none", edgecolors=st["color"], lw=1.0, zorder=4)
    moves = sorted(at[at.features == "F2+F3"].pos.unique())
    ax.axhline(0.5, color=pl.AXIS, lw=0.9, ls=":")
    ax.text(moves[0], 0.497, "chance", fontsize=6.5, color=pl.INK2, ha="left", va="top")
    ax.set_xticks(moves, [str(int(m)) for m in moves], fontsize=7)
    ax.set_xlabel("Move n (board after n moves)")
    ax.set_ylabel("ROC-AUC, pre-AI vs post-AI")
    ax.set_title("Board features at move n", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper right")

    t = at[at.features == "F1 single k"].sort_values("pos")
    ax2.fill_between(t.pos, t.lo, t.hi, color=pl.INK2, alpha=0.13, lw=0)
    ax2.plot(t.pos, t.auc, color=pl.INK2, marker="D", ms=4, lw=1.4, label="LLR of prefix S_k alone")
    f1 = at[at.features == "F1"].iloc[0]
    ax2.axhspan(f1.lo, f1.hi, color=pl.INK, alpha=0.08, lw=0)
    ax2.axhline(f1.auc, color=pl.INK, lw=1.4, label=f"LR on all {K} LLRs: {f1.auc:.3f}")
    ax2.axhline(0.5, color=pl.AXIS, lw=0.9, ls=":")
    ax2.set_xticks(range(1, K + 1))
    ax2.set_xlabel("Opening depth k (moves)")
    ax2.set_title("Opening prefixes (cross-fitted)", loc="left", fontsize=9)
    ax2.legend(fontsize=7, loc="lower right")
    n_pre, n_post = int((coh.label == 0).sum()), int((coh.label == 1).sum())
    yrs = coh.year
    fig.suptitle("How well does a position reveal its era? Test AUC by move", x=0.01, ha="left", fontsize=9.5,
                 color=pl.INK)
    fig.text(0.01, -0.05, f"N = {n_pre:,} pre-AI ({yrs[coh.label == 0].min()}–{yrs[coh.label == 0].max()}) and "
                          f"{n_post:,} post-AI ({yrs[coh.label == 1].min()}–{yrs[coh.label == 1].max()}) games of ≥ 150 moves, "
                          f"the same games and folds at every n; {len(splits)} folds (5-fold × 3). Line: mean test AUC; "
                          f"band: 95% Nadeau–Bengio corrected interval.", fontsize=7, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    pl.save(fig, "fig_p4_auc_by_move", P.figures)


def make_importance_fig(P, imp, coh):
    panels = list(imp.groupby(["model", "n"], sort=True).groups.keys())
    order = list(GROUPS)
    fig, axes = pl.plt.subplots(1, len(panels), figsize=(1.9 * len(panels) + 1.4, 2.9), sharey=True, sharex=True,
                                squeeze=False)
    agg = imp.groupby(["model", "n", "group"]).drop.agg(["mean", "std"])
    xmin, xmax = min(0.0, agg["mean"].min()), agg.eval("mean + std").max()
    pad = 0.08 * (xmax - xmin)
    for ax, (model, n) in zip(axes[0], panels):
        g = imp[(imp.model == model) & (imp.n == n)].groupby("group").drop.agg(["mean", "std"]).reindex(order)
        yy = np.arange(len(order))[::-1]
        ax.barh(yy, g["mean"], xerr=g["std"], height=0.6, color=pl.INK2, error_kw=dict(ecolor=pl.INK, lw=0.9, capsize=2))
        ax.axvline(0, color=pl.AXIS, lw=0.8)
        ax.set_xlim(xmin - pad, xmax + pad)
        auc = imp[(imp.model == model) & (imp.n == n)].auc.mean()
        ax.set_title(f"{MODEL_NAMES[model]}\nmove {n} (AUC {auc:.3f})", loc="left", fontsize=7.8)
        ax.tick_params(labelsize=6.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("AUC drop", fontsize=7.5)
    axes[0, 0].set_yticks(np.arange(len(order))[::-1], order, fontsize=7.5)
    fig.suptitle("Which feature groups carry the era signal? Group permutation importance", x=0.01, ha="left",
                 fontsize=9.5, color=pl.INK)
    fig.text(0.01, -0.08, f"N = {len(coh):,} games; bars: mean drop in test AUC when the group's columns are permuted "
                          f"jointly (10 permutations), error bar: SD over the 5 test folds of the first CV repeat.",
             fontsize=7, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    pl.save(fig, "fig_p4_importance", P.figures)


if __name__ == "__main__":
    sys.exit(main())
