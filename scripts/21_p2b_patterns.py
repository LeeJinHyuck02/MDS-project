"""P2b: Zipf-Mandelbrot and Heaps laws of 3x3 local patterns by move window (H2, deep part).

Outputs
  <tables>/table_p2b_fits.csv   per (window, era): alpha/b (Z-M MLE), alpha (Zipf), dAIC/token, beta, n_types, H;
                                per (window, contrast): delta with subsampling interval and exact permutation p
  <tables>/table_p2_fits.csv    P2a rows + P2b rows (merged)
  <figures>/fig_p2_patterns_by_window
  <results>/p2.json             adds P2b results and the overall H2 verdict
"""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.config import cli, write_json
from goera.p2 import (PAT_STATS, PERM_STATS, _G, group_sample, n_valid_patterns, pattern_permutation_test, pattern_stats,
                      tok_rng, tokens_per_game, window_tokens)
from goera.sample import choose_n_per_year, last_complete_year

DIV_SIGN = {"alpha_zm": -1, "beta_heaps": +1, "H_mm": +1, "alpha_zipf": -1}


def main() -> None:
    cfg, _ = cli(__doc__)
    P, c2, eras, smp = cfg.paths, cfg["p2"], cfg["eras"], cfg["sampling"]
    t0 = time.time()
    windows = [tuple(w) for w in c2["windows"]]
    wlab = [f"{a}–{b}" for a, b in windows]

    pt = pd.read_parquet(P.processed / "patterns.parquet")
    g = pd.read_parquet(P.processed / "games.parquet", columns=["game_id", "year"])
    pt = pt.merge(g, on="game_id", how="left")
    pats = [np.asarray(p, dtype=np.int32) for p in pt["pats"]]
    years = pt["year"].to_numpy().astype(int)
    counts_all = pd.read_parquet(P.processed / "prefixes.parquet", columns=["year"])["year"].value_counts()
    T = last_complete_year(counts_all.sort_index(), eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))
    counts = pd.Series(years).value_counts().sort_index()
    N, _ = choose_n_per_year(counts, range(pre[0], T + 1), smp["n_cap"], smp["n_frac"])
    M = N * len(pre)
    B = min(30, smp["B"])
    seed = cfg.seed
    n_valid = n_valid_patterns()

    rng = np.random.default_rng([seed, 2002])
    perms = {y: [rng.permutation(np.flatnonzero(years == y)) for _ in range(B)] for y in range(pre[0], T + 1)}

    # token budget per window: 0.9 x M x (smallest yearly mean of tokens per game), so that any
    # year-balanced group of M games - including permuted groups - has at least T_w tokens
    yrs_all = list(range(pre[0], T + 1))
    tpg = [tokens_per_game(pats, years, w, yrs_all) for w in windows]
    Tw = [int(0.9 * M * min(t.values())) for t in tpg]
    n_min = float(min(c2["heaps_nmin"], min(Tw) // 6))
    grids = [np.unique(np.round(np.logspace(np.log10(n_min), np.log10(t), 15))) for t in Tw]
    print(f"T={T} N={N} M={M} windows={wlab} tokens per window={Tw} valid 3x3 classes={n_valid}")

    groups = {"pre": pre, "post": post}
    cache = P.interim / f"p2b_cache_N{N}_B{B}.pkl"
    if cache.exists() and not cfg.force:
        with open(cache, "rb") as fh:
            C = pickle.load(fh)
        S, rankfreq, bdelta, obs, p_perm, n_rel = (C[k] for k in ("S", "rankfreq", "bdelta", "obs", "p_perm", "n_rel"))
        print(f"[cache] loaded {cache.name} (use --force to recompute)")
    else:
        S, rankfreq, bdelta, obs, p_perm, n_rel = compute(pats, perms, pre, post, M, windows, Tw, grids, n_min, B,
                                                          seed, cfg, groups, t0)
        with open(cache, "wb") as fh:
            pickle.dump(dict(S=S, rankfreq=rankfreq, bdelta=bdelta, obs=obs, p_perm=p_perm, n_rel=n_rel), fh)
    report(cfg, P, pre, post, M, windows, wlab, Tw, B, n_valid, groups, S, rankfreq, bdelta, obs, p_perm, n_rel, t0)


def compute(pats, perms, pre, post, M, windows, Tw, grids, n_min, B, seed, cfg, groups, t0):
    eras = cfg["eras"]
    T = post[-1]
    # ---- main draws ------------------------------------------------------------------------------
    S = {e: np.empty((B, len(windows), len(PAT_STATS))) for e in groups}
    rankfreq = {}
    for r in range(B):
        for e, yrs in groups.items():
            idx = group_sample(perms, yrs, M, r)
            for wi, w in enumerate(windows):
                toks = window_tokens(pats, idx, w, Tw[wi], tok_rng(seed, r, yrs, wi))
                S[e][r, wi] = pattern_stats(toks, grids[wi], n_min, full=True)
                if r == 0:
                    rankfreq[(e, wi)] = np.sort(np.unique(toks, return_counts=True)[1])[::-1]
    print(f"main draws done ({time.time() - t0:.0f}s); draws with fewer tokens than T_w: {_G.get('short_draws', 0)}")

    # ---- other boundaries: sign check --------------------------------------------------------------
    B_b = min(10, B)
    bdelta = {}
    for b in cfg["boundaries"]:
        if b == eras["post_start"]:
            continue
        post_b = list(range(b, T + 1))
        d = np.zeros((B_b, len(windows), len(PERM_STATS)))
        for r in range(B_b):
            idx = group_sample(perms, post_b, M, r)
            for wi, w in enumerate(windows):
                toks = window_tokens(pats, idx, w, Tw[wi], tok_rng(seed, r, post_b, wi))
                d[r, wi] = (pattern_stats(toks, grids[wi], n_min, full=False)
                            - S["pre"][r, wi, [m for _, m in PERM_STATS]])
        bdelta[b] = d

    # ---- exact permutation test --------------------------------------------------------------------
    t1 = time.time()
    obs, p_perm, n_rel = pattern_permutation_test(pats, perms, pre, post, M, windows, Tw, grids, n_min, R=3,
                                                  seed=seed, n_workers=cfg.workers)
    print(f"permutation test: {n_rel} relabelings in {time.time() - t1:.0f}s")
    return S, rankfreq, bdelta, obs, p_perm, n_rel


def report(cfg, P, pre, post, M, windows, wlab, Tw, B, n_valid, groups, S, rankfreq, bdelta, obs, p_perm, n_rel,
           t0):
    eras = cfg["eras"]
    # ---- table ----------------------------------------------------------------------------------
    main_b = f"boundary_{eras['post_start']}"
    rows = []
    for e in groups:
        for wi in range(len(windows)):
            for m, name in enumerate(PAT_STATS):
                v = S[e][:, wi, m]
                rows.append(dict(part="P2b", window=wlab[wi], contrast="", era=e, metric=name, est=v.mean(),
                                 se=v.std(ddof=1), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5),
                                 n_tokens=Tw[wi], p_perm=np.nan))
    D = S["post"] - S["pre"]
    detail = {}
    for wi in range(len(windows)):
        saturated = bool(max(S["pre"][:, wi, 5].mean(), S["post"][:, wi, 5].mean()) >= 0.9 * n_valid)
        res = {"saturated_beta": saturated}
        for j, (name, m) in enumerate(PERM_STATS):
            v = D[:, wi, m]
            lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
            stable = all(np.sign(d[:, wi, j].mean()) == np.sign(v.mean()) for d in bdelta.values())
            sig = (p_perm[wi, j] < 0.05) and (lo > 0 or hi < 0) and stable
            usable = not (name == "beta_heaps" and saturated)
            direction = "diversify" if np.sign(v.mean()) == DIV_SIGN[name] else "converge"
            res[name] = dict(delta=v.mean(), lo=lo, hi=hi, p_perm=p_perm[wi, j], sign_stable=stable,
                             significant=bool(sig and usable), used=usable, direction=direction)
            rows.append(dict(part="P2b", window=wlab[wi], contrast=main_b, era="post-pre", metric=name,
                             est=v.mean(), se=v.std(ddof=1), lo=lo, hi=hi, n_tokens=Tw[wi], p_perm=p_perm[wi, j]))
            for b, d in bdelta.items():
                rows.append(dict(part="P2b", window=wlab[wi], contrast=f"boundary_{b}", era="post-pre", metric=name,
                                 est=d[:, wi, j].mean(), se=d[:, wi, j].std(ddof=1),
                                 lo=np.percentile(d[:, wi, j], 2.5), hi=np.percentile(d[:, wi, j], 97.5),
                                 n_tokens=Tw[wi], p_perm=np.nan))
        detail[wlab[wi]] = res
    tab = pd.DataFrame(rows)
    tab.to_csv(P.tables / "table_p2b_fits.csv", index=False)
    p2a_path = P.tables / "table_p2_fits.csv"
    if p2a_path.exists():
        p2a = pd.read_csv(p2a_path)
        p2a = p2a[p2a.part == "P2a"]
        pd.concat([p2a, tab], ignore_index=True).to_csv(p2a_path, index=False)

    # ---- verdicts (pre-registered) -----------------------------------------------------------------
    def window_verdict(res):
        dirs = {res[n]["direction"] for n in ("alpha_zm", "beta_heaps") if res[n]["significant"]}
        return {frozenset({"diversify"}): "supported", frozenset({"converge"}): "rejected (convergence)",
                frozenset({"diversify", "converge"}): "mixed"}.get(frozenset(dirs), "rejected (no change)")

    wverd = {w: window_verdict(detail[w]) for w in wlab}
    deep = wlab[2:]
    dv = [wverd[w] for w in deep]
    sup, conv = "supported" in dv, any(v.startswith("rejected (conv") for v in dv)
    if sup and not conv:
        h2 = "supported"
    elif conv and not sup:
        h2 = "rejected (convergence)"
    elif sup and conv:
        h2 = "mixed"
    elif any(v == "mixed" for v in dv):
        h2 = "mixed"
    else:
        h2 = "rejected (no change)"
    print("window verdicts:", wverd, "-> H2 (pre-registered):", h2)

    # ---- overall verdict (rule added after seeing the result): report the pre-registered verdict, and set the
    # overall verdict to "mixed" when it does not survive Holm over the deep-window verdict tests or
    # when the permutation-tested auxiliary metrics (entropy, pure Zipf alpha) point the other way.
    from goera.stats import holm

    tests = [(w, n) for w in deep for n in ("alpha_zm", "beta_heaps") if detail[w][n]["used"]]
    p_holm = holm([detail[w][n]["p_perm"] for w, n in tests])
    holm_sig = {f"{w}:{n}": bool(ph < 0.05 and detail[w][n]["significant"]) for (w, n), ph in zip(tests, p_holm)}
    aux_dirs = set()
    for w in deep:
        for n in ("H_mm", "alpha_zipf"):
            r_ = detail[w][n]
            if r_["significant"]:
                aux_dirs.add(r_["direction"])
    pre_dir = {"supported": "diversify", "rejected (convergence)": "converge"}.get(h2)
    robust = any(holm_sig.values()) if pre_dir else True
    contradicted = pre_dir is not None and any(d != pre_dir for d in aux_dirs)
    overall = h2 if (robust and not contradicted) else "mixed"
    print(f"H2 overall: {overall} (Holm-robust: {robust}; auxiliary directions in deep windows: {sorted(aux_dirs)})")

    p2_path = P.results / "p2.json"
    summary = json.loads(p2_path.read_text(encoding="utf-8")) if p2_path.exists() else {}
    deepest = len(windows) - 1
    summary["P2b"] = {
        "windows": wlab, "tokens_per_window": Tw, "n_valid_3x3_classes": n_valid, "B": B, "n_relabelings": n_rel,
        "window_verdicts": wverd, "detail": detail,
        "alpha_zm": {w: {"pre": S["pre"][:, i, 0].mean(), "post": S["post"][:, i, 0].mean()} for i, w in enumerate(wlab)},
        "beta": {w: {"pre": S["pre"][:, i, 4].mean(), "post": S["post"][:, i, 4].mean()} for i, w in enumerate(wlab)},
        "H_mm": {w: {"pre": S["pre"][:, i, 6].mean(), "post": S["post"][:, i, 6].mean()} for i, w in enumerate(wlab)},
        "daic_per_token": {w: S["pre"][:, i, 3].mean() for i, w in enumerate(wlab)},
        "seconds": round(time.time() - t0, 1),
    }
    summary["verdict_pre_registered"] = h2
    summary["verdict"] = overall
    summary["verdict_notes"] = {
        "holm_deep_tests": {f"{w}:{n}": float(ph) for (w, n), ph in zip(tests, p_holm)},
        "holm_robust": robust, "auxiliary_directions_deep": sorted(aux_dirs), "contradicted": contradicted,
    }
    summary["alpha_deep"] = {"pre": S["pre"][:, deepest, 0].mean(), "post": S["post"][:, deepest, 0].mean(),
                             "window": wlab[deepest]}
    summary["beta_deep"] = {"pre": S["pre"][:, deepest, 4].mean(), "post": S["post"][:, deepest, 4].mean(),
                            "window": wlab[deepest]}
    write_json(summary, p2_path)

    # ---- figure ---------------------------------------------------------------------------------
    pl.setup()
    col = {"pre": pl.BLUE, "post": pl.ORANGE}
    lab = {"pre": f"Pre-AI {pre[0]}–{pre[-1]}", "post": f"Post-AI {post[0]}–{post[-1]}"}
    fig = pl.plt.figure(figsize=(7.6, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.6, wspace=0.45)
    top = [fig.add_subplot(gs[0, i]) for i in range(4)]
    bot = [fig.add_subplot(gs[1, i]) for i in range(4)]
    for wi, ax in enumerate(top):
        for e in groups:
            f = rankfreq[(e, wi)]
            ax.plot(np.arange(1, f.size + 1), f / f.sum(), color=col[e], lw=1.4, label=lab[e])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"moves {wlab[wi]}", loc="left", fontsize=8.5)
        ax.set_xlabel("Rank", fontsize=8)
        ax.tick_params(labelsize=7)
        d = detail[wlab[wi]]["alpha_zm"]
        ptop = "p < 0.001" if d["p_perm"] < 0.001 else f"p = {d['p_perm']:.3f}"
        ax.text(0.04, 0.04, f"Δα(Z–M) {d['delta']:+.3f}\n{ptop}", transform=ax.transAxes, fontsize=6.8,
                color=pl.INK, va="bottom")
    top[0].set_ylabel("Relative frequency", fontsize=8)
    # bottom row: post - pre difference by window for each permutation-tested statistic
    x = np.arange(len(windows))
    titles = {"alpha_zm": "Δ Zipf–Mandelbrot α\n(− = heavier tail)", "beta_heaps": "Δ Heaps β\n(+ = faster novelty)",
              "H_mm": "Δ pattern entropy [bits]\n(+ = more diverse)", "alpha_zipf": "Δ Zipf α (b = 0)\n(− = flatter)"}
    for ax, (name, m) in zip(bot, PERM_STATS):
        for wi in range(len(windows)):
            d = detail[wlab[wi]][name]
            hollow = name == "beta_heaps" and detail[wlab[wi]]["saturated_beta"]
            ax.plot([wi, wi], [d["lo"], d["hi"]], color=pl.INK2, lw=1.4)
            ax.plot(wi, d["delta"], "o", ms=5, color=pl.INK, mfc="white" if hollow else pl.INK)
            ptxt = "p<.001" if d["p_perm"] < 0.001 else f"p={d['p_perm']:.3f}".replace("0.", ".")
            ax.annotate(ptxt, (wi, d["hi"]), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.3, color=pl.INK2)
        ax.axhline(0, color=pl.AXIS, lw=0.9, zorder=0)
        ax.set_xticks(x, wlab, fontsize=6.3, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(windows) - 0.4)
        ax.margins(y=0.25)
        ax.set_xlabel("Move window", fontsize=8)
        ax.set_title(titles[name], loc="left", fontsize=7.8)
        ax.tick_params(labelsize=6.8)
    bot[0].set_ylabel("Post − pre difference", fontsize=8)
    bot[1].text(0.02, 0.02, "hollow: saturated", transform=bot[1].transAxes, fontsize=6.3, color=pl.INK2)
    h, l = top[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=2, fontsize=8, bbox_to_anchor=(0.01, 0.965))
    fig.suptitle("3×3 local patterns around each move, by move window (D4-canonical, own/opponent colours)",
                 x=0.01, ha="left", fontsize=9.5, color=pl.INK)
    fig.text(0.01, -0.045, f"Each era: {M:,} games pooled year-balanced; tokens per window equalised across eras "
                           f"({', '.join(f'{t:,}' for t in Tw)}). Bottom: post − pre, mean of {B} draws with "
                           f"2.5–97.5% range; p: exact year-label permutation test ({n_rel:,} relabelings).",
             fontsize=7, color=pl.INK2, wrap=True)
    pl.save(fig, "fig_p2_patterns_by_window", P.figures)

    print(f"done in {time.time() - t0:.0f}s")
    print(tab[tab.era == "post-pre"][tab.contrast == main_b][["window", "metric", "est", "lo", "hi", "p_perm"]]
          .round(4).to_string(index=False))
    print(tab[(tab.era != "post-pre")].pivot_table(index=["window", "era"], columns="metric", values="est")
          .round(4).to_string())


if __name__ == "__main__":
    sys.exit(main())
