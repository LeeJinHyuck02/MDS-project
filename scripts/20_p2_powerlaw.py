"""P2a: Zipf and Heaps laws of canonical opening sequences S_k (H2).

Outputs
  <tables>/table_p2_fits.csv   per (k, era): alpha (OLS top-100), beta (Heaps), tau/xmin/LR vs lognormal, c;
                               per (k, contrast): delta with subsampling interval and exact permutation p
  <figures>/fig_p2_zipf_openings, fig_p2_heaps
  <results>/p2.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.config import cli, rng_for, write_json
from goera.p2 import group_sample, sample_stats, year_permutation_test
from goera.powerlaw_fit import clauset, heaps_perm, rarefaction
from goera.sample import choose_n_per_year, last_complete_year


def main() -> None:
    cfg, _ = cli(__doc__)
    P, c2, eras, smp = cfg.paths, cfg["p2"], cfg["eras"], cfg["sampling"]
    t0 = time.time()
    # table/JSON over ks_table (added 2026-12-07 so the report can show alpha and beta by depth like the
    # entropy profile); the 2x2 figures and the robustness script keep the original ks
    ks = list(c2.get("ks_table", c2["ks"]))
    fig_ks = [(j, k) for j, k in enumerate(ks) if k in c2["ks"]]
    pref = pd.read_parquet(P.processed / "prefixes.parquet")
    cols = pref[[f"p{k:02d}" for k in ks]].to_numpy()
    years = pref["year"].to_numpy().astype(int)
    counts = pd.Series(years).value_counts().sort_index()
    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))
    N, _ = choose_n_per_year(counts, range(pre[0], T + 1), smp["n_cap"], smp["n_frac"])
    M = N * len(pre)
    B, r_fit = smp["B"], c2["r_fit"]
    n_min = float(min(c2["heaps_nmin"], M // 6))  # scaled down only in --sample runs
    n_grid = np.unique(np.round(np.logspace(np.log10(n_min), np.log10(M), 15)))
    print(f"T={T} N={N} M={M} ks={ks} heaps n in [{n_min:.0f}, {M}]")

    rng = rng_for(cfg.seed, "p2", "perms")
    perms = {y: [rng.permutation(np.flatnonzero(years == y)) for _ in range(B)] for y in range(pre[0], T + 1)}

    # ---- main contrast: B era-pooled draws ----------------------------------------------------
    S = {"pre": np.empty((B, len(ks), 3)), "post": np.empty((B, len(ks), 3))}
    groups = {"pre": pre, "post": post}
    rankfreq = {(e, k): [] for e in groups for k in ks}
    rare_grid = np.unique(np.round(np.logspace(0, np.log10(M), 40)))
    rare = {(e, k): [] for e in groups for k in ks}
    taus = []
    B_tau = min(20, B)
    for r in range(B):
        for e, yrs in groups.items():
            idx = group_sample(perms, yrs, M, r)
            S[e][r] = sample_stats(cols, idx, r_fit, n_grid, n_min)
            for j, k in enumerate(ks):
                _, cnt = np.unique(cols[idx, j], return_counts=True)
                rankfreq[(e, k)].append(np.sort(cnt)[::-1])
                rare[(e, k)].append(rarefaction(cnt, rare_grid))
                if r < B_tau:
                    taus.append(dict(era=e, k=k, rep=r, **clauset(cnt, c2["min_tail"])))
    print(f"main draws done ({time.time() - t0:.0f}s)")
    tau_df = pd.DataFrame(taus)

    # ---- other boundaries: sign check ---------------------------------------------------------
    B_b = min(30, B)
    bstats = {}
    for b in cfg["boundaries"]:
        if b == eras["post_start"]:
            continue
        post_b = list(range(b, T + 1))
        d = np.stack([sample_stats(cols, group_sample(perms, post_b, M, r), r_fit, n_grid, n_min)
                      - S["pre"][r] for r in range(B_b)])
        bstats[b] = d
    # ---- exact permutation test over years (main boundary) -----------------------------------
    t1 = time.time()
    obs, p_perm, n_rel = year_permutation_test(cols, perms, pre, post, M, r_fit, n_grid, n_min, R=5,
                                               n_workers=cfg.workers)
    print(f"permutation test: {n_rel} relabelings in {time.time() - t1:.0f}s")

    # ---- table ---------------------------------------------------------------------------------
    rows = []
    mnames = ["alpha_ols", "beta_heaps", "c"]
    for e in groups:
        for j, k in enumerate(ks):
            for m, name in enumerate(mnames):
                v = S[e][:, j, m]
                rows.append(dict(part="P2a", k=k, contrast="", era=e, metric=name, est=v.mean(), se=v.std(ddof=1),
                                 lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), n_tokens=M,
                                 n_types=float(np.mean([len(x) for x in rankfreq[(e, k)]])), p_perm=np.nan))
            t = tau_df[(tau_df.era == e) & (tau_df.k == k)]
            for name in ("tau", "xmin", "n_tail", "R_ln", "p_ln"):
                v = t[name].to_numpy(dtype=float)
                rows.append(dict(part="P2a", k=k, contrast="", era=e, metric=name, est=np.nanmean(v),
                                 se=np.nanstd(v, ddof=1) if np.isfinite(v).sum() > 1 else np.nan,
                                 lo=np.nanpercentile(v, 2.5) if np.isfinite(v).any() else np.nan,
                                 hi=np.nanpercentile(v, 97.5) if np.isfinite(v).any() else np.nan,
                                 n_tokens=M, n_types=np.nan, p_perm=np.nan))
            rows.append(dict(part="P2a", k=k, contrast="", era=e, metric="tau_mle_se", est=np.nanmean(t["sigma"]),
                             se=np.nan, lo=np.nan, hi=np.nan, n_tokens=M, n_types=np.nan, p_perm=np.nan))
    main_b = f"boundary_{eras['post_start']}"
    D_main = S["post"] - S["pre"]
    for j, k in enumerate(ks):
        for m, name in enumerate(mnames[:2]):
            v = D_main[:, j, m]
            rows.append(dict(part="P2a", k=k, contrast=main_b, era="post-pre", metric=name, est=v.mean(),
                             se=v.std(ddof=1), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), n_tokens=M,
                             n_types=np.nan, p_perm=p_perm[j, m]))
            rows.append(dict(part="P2a", k=k, contrast=main_b + "_perm_stat", era="post-pre", metric=name,
                             est=obs[j, m], se=np.nan, lo=np.nan, hi=np.nan, n_tokens=M, n_types=np.nan,
                             p_perm=p_perm[j, m]))
            for b, d in bstats.items():
                v = d[:, j, m]
                rows.append(dict(part="P2a", k=k, contrast=f"boundary_{b}", era="post-pre", metric=name,
                                 est=v.mean(), se=v.std(ddof=1), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5),
                                 n_tokens=M, n_types=np.nan, p_perm=np.nan))
    tab = pd.DataFrame(rows)
    out = P.tables / "table_p2_fits.csv"
    if out.exists():  # keep the P2b rows that 21_p2b_patterns.py appended
        old = pd.read_csv(out)
        tab = pd.concat([tab, old[old.part != "P2a"]], ignore_index=True)
    tab.to_csv(out, index=False)

    # ---- H2 (P2a) verdict, pre-registered rule ---------------------------------------------------
    c_pre, c_post = S["pre"][:, :, 2].mean(0), S["post"][:, :, 2].mean(0)
    reliable = [k for j, k in enumerate(ks) if c_pre[j] <= 0.5 and c_post[j] <= 0.5]
    k2 = max(reliable) if reliable else None
    detail = {}
    for j, k in enumerate(ks):
        res = {}
        for m, name, div_sign in ((0, "alpha", -1), (1, "beta", +1)):
            v = D_main[:, j, m]
            lo, hi, p = np.percentile(v, 2.5), np.percentile(v, 97.5), p_perm[j, m]
            stable = all(np.sign(d[:, j, m].mean()) == np.sign(v.mean()) for d in bstats.values())
            sig = (p < 0.05) and (lo > 0 or hi < 0) and stable
            direction = "diversify" if np.sign(v.mean()) == div_sign else "converge"
            res[name] = dict(delta=v.mean(), lo=lo, hi=hi, p_perm=p, sign_stable=stable, significant=sig,
                             direction=direction)
        detail[k] = res
    if k2 is None:
        verdict = "undetermined (no reliable k)"
    else:
        sig_dirs = {r["direction"] for r in detail[k2].values() if r["significant"]}
        verdict = {frozenset({"diversify"}): "supported", frozenset({"converge"}): "rejected (convergence)",
                   frozenset({"diversify", "converge"}): "mixed"}.get(frozenset(sig_dirs), "rejected (no change)")
    print(f"H2 (P2a): {verdict}  at k = {k2}  (reliable ks {reliable})")
    jk = ks.index(k2) if k2 else 0
    summary = {
        "N": N, "M": M, "B": B, "T": T, "ks": ks, "reliable_ks": reliable, "k_deepest_reliable": k2,
        "verdict_P2a": verdict, "n_relabelings": n_rel,
        "alpha": {"pre": S["pre"][:, jk, 0].mean(), "post": S["post"][:, jk, 0].mean()},
        "beta": {"pre": S["pre"][:, jk, 1].mean(), "post": S["post"][:, jk, 1].mean()},
        "c": {int(k): {"pre": c_pre[j], "post": c_post[j]} for j, k in enumerate(ks)},
        "detail": {int(k): v for k, v in detail.items()},
        "seconds": round(time.time() - t0, 1),
    }
    p2_path = P.results / "p2.json"
    if p2_path.exists():  # keep what 21_p2b_patterns.py added (P2b results, overall verdict)
        prev = json.loads(p2_path.read_text(encoding="utf-8"))
        summary.update({k: v for k, v in prev.items() if k not in summary})
    write_json(summary, p2_path)

    # ---- figures -------------------------------------------------------------------------------
    pl.setup()
    lab = {"pre": f"Pre-AI {pre[0]}–{pre[-1]}", "post": f"Post-AI {post[0]}–{post[-1]}"}
    col = {"pre": pl.BLUE, "post": pl.ORANGE}

    def p_txt(p):
        return f"p = {p:.4f}" if p < 0.001 else f"p = {p:.3f}"

    fig, axes = pl.plt.subplots(2, 2, figsize=(7.4, 6.0))
    for ax, (j, k) in zip(axes.ravel(), fig_ks):
        for e in groups:
            arrs = rankfreq[(e, k)]
            # average frequency at each rank over the draws that have that rank, up to the median
            # number of types (zero-padding shorter draws would drag the tail below 1)
            L = max(len(a) for a in arrs)
            L_med = int(np.median([len(a) for a in arrs]))
            mean_f = np.nanmean([np.pad(a.astype(float), (0, L - len(a)), constant_values=np.nan) for a in arrs],
                                axis=0)[:L_med]
            ax.plot(np.arange(1, mean_f.size + 1), mean_f, color=col[e], lw=1.6, label=lab[e])
        ax.axvspan(1, r_fit, color=pl.GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        d = detail[k]["alpha"]
        rel = "" if k in reliable else " (c > 0.5)"
        ax.set_title(f"k = {k}{rel}", loc="left", color=pl.INK if k in reliable else pl.INK2)
        ax.text(0.97, 0.97, f"α pre {S['pre'][:, j, 0].mean():.2f}, post {S['post'][:, j, 0].mean():.2f}\n"
                            f"Δα {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}], {p_txt(d['p_perm'])}\n"
                            f"c pre {c_pre[j]:.2f}, post {c_post[j]:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color=pl.INK)
        ax.set_xlabel("Rank r")
        ax.set_ylabel("Frequency f(r)")
        ax.tick_params(labelsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Rank–frequency of canonical k-move opening sequences (grey: OLS fit range, top 100 ranks)",
                 x=0.01, ha="left", fontsize=9.5, color=pl.INK)
    fig.text(0.01, -0.06, f"Each era: {M:,} games pooled year-balanced, mean over {B} draws without replacement. "
                          f"Δα = post − pre (2.5–97.5% over draws); p = exact year-label permutation test "
                          f"({n_rel:,} relabelings). c = distinct sequences / {M:,}.",
             fontsize=7, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pl.save(fig, "fig_p2_zipf_openings", P.figures)

    fig, axes = pl.plt.subplots(2, 2, figsize=(7.4, 6.0))
    rng = rng_for(cfg.seed, "p2", "heaps_band")
    for ax, (j, k) in zip(axes.ravel(), fig_ks):
        for e, yrs in groups.items():
            ids = cols[group_sample(perms, yrs, M, 0), j]
            band = heaps_perm(ids, rare_grid, c2["heaps_perms"], rng)
            ax.fill_between(rare_grid, band.min(0), band.max(0), color=col[e], alpha=0.25, lw=0)
            ax.plot(rare_grid, np.mean(rare[(e, k)], axis=0), color=col[e], lw=1.6, label=lab[e])
        ax.axvspan(n_min, M, color=pl.GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        d = detail[k]["beta"]
        rel = "" if k in reliable else " (c > 0.5)"
        ax.set_title(f"k = {k}{rel}", loc="left", color=pl.INK if k in reliable else pl.INK2)
        ax.text(0.03, 0.97, f"β pre {S['pre'][:, j, 1].mean():.3f}, post {S['post'][:, j, 1].mean():.3f}\n"
                            f"Δβ {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}], {p_txt(d['p_perm'])}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7, color=pl.INK)
        ax.set_xlabel("Games n")
        ax.set_ylabel("Distinct sequences V(n)")
        ax.tick_params(labelsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Heaps curves of canonical k-move sequences (grey: fit range n ≥ {n_min:,.0f})", x=0.01, ha="left",
                 fontsize=9.5, color=pl.INK)
    fig.text(0.01, -0.06, f"Line: exact rarefaction E[V(n)], mean over {B} draws of {M:,} games per era; band: range "
                          f"over {c2['heaps_perms']} random orderings of one draw. Δβ = post − pre (2.5–97.5% over "
                          f"draws); p = exact year-label permutation test.",
             fontsize=7, color=pl.INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pl.save(fig, "fig_p2_heaps", P.figures)

    print(f"done in {time.time() - t0:.0f}s")
    tab = tab[tab.part == "P2a"]
    show = tab[(tab.era == "post-pre") & (tab.contrast == main_b)][["k", "metric", "est", "lo", "hi", "p_perm"]]
    print(show.round(4).to_string(index=False))
    print(tab[(tab.era != "post-pre") & tab.metric.isin(["alpha_ols", "beta_heaps", "c", "tau", "R_ln", "p_ln"])]
          .pivot_table(index=["k", "era"], columns="metric", values="est").round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
