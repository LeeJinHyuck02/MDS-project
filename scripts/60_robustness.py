"""Robustness of H1-H4 to sample restrictions and analysis settings.

Every condition re-runs the main analysis code path with a game subset or another setting and
applies the same pre-registered rule. The "baseline" condition (full data, main settings and main
random streams) must reproduce the main results; the script stops if it does not.

Outputs
  <tables>/table_robustness.csv   one row per (hypothesis, condition, tracked effect) with a plain-language status
  <tables>/table_robustness_verdicts.csv   one row per (hypothesis, condition): verdict code and sentence
  <figures>/fig_robust_p1, fig_robust_p4
  <results>/robustness.json
  <interim>/robust/*.pkl          per-condition cache (delete or --force to recompute)
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from goera import plotting as pl
from goera.classify import cv_splits, fit_auc, make_cohort
from goera.config import cli, rng_for, write_json
from goera.entropy import yearly_profiles
from goera.features import FEATURE_COLS, features_cached
from goera.p2 import group_sample, sample_stats, year_permutation_test
from goera.sample import allocate, choose_n_per_year, last_complete_year
from goera.stats import holm, year_boot_diff, year_perm_p
from goera.tda import KEYS, betti_curves, betti_grid, diagrams_cached, energy_year_block_test, w1_matrices
from goera.verdicts import direction, h1_verdict, h3_verdict, h4_verdict, p2a_verdict, status

FA = [f"{k}_{s}" for k in KEYS for s in ("total", "entropy", "count_tau0.5")]
FA_TAU1 = [f"{k}_{s}" for k in KEYS for s in ("total", "entropy", "count_tau1")]
K_P1 = 8


# ============================================================ conditions
def conditions(cfg, games: pd.DataFrame, pre, post, T) -> dict[str, dict]:
    """name -> dict(mask over games, label, note)."""
    smp = cfg["sampling"]
    all_ = np.ones(len(games), dtype=bool)
    out = {"baseline": dict(mask=all_, label="기준(전체 데이터, 본 분석 설정)", note="")}
    out["japan_domestic"] = dict(mask=~games["is_international"].to_numpy(dtype=bool), label="일본 국내 기전만", note="")
    out["komi_6.5"] = dict(mask=(games["komi"] == 6.5).to_numpy(), label="덤 6.5만", note="")
    a = games[games.year.isin(list(pre) + list(post))]
    era = np.where(a.year.isin(list(pre)), "pre", "post")
    pl_ = pd.concat([pd.DataFrame({"p": a.black.to_numpy(), "era": era}), pd.DataFrame({"p": a.white.to_numpy(), "era": era})])
    c = pl_.groupby(["p", "era"]).size().unstack(fill_value=0)
    q = set(c[(c.get("pre", 0) >= 20) & (c.get("post", 0) >= 20)].index)
    both = (games.black.isin(q) & games.white.isin(q)).to_numpy()
    N_both, _ = choose_n_per_year(games[both].year.value_counts(), range(pre[0], T + 1), smp["n_cap"], smp["n_frac"])
    if N_both >= smp["min_year_games"]:
        out["players_both_eras"] = dict(mask=both, label="두 시대 모두 20국 이상 둔 기사끼리의 대국",
                                        note=f"해당 기사 {len(q)}명")
    else:
        out["players_both_eras"] = dict(mask=(games.black.isin(q) | games.white.isin(q)).to_numpy(),
                                        label="두 시대 모두 20국 이상 둔 기사가 한쪽 이상인 대국(완화)",
                                        note=f"해당 기사 {len(q)}명, 양쪽 조건은 N = {N_both}로 부족")
    cc = a.groupby(["collection", np.where(a.year.isin(list(pre)), "pre", "post")]).size().unstack(fill_value=0)
    com = set(cc[(cc.get("pre", 0) >= 10) & (cc.get("post", 0) >= 10)].index)
    out["common_collections"] = dict(mask=games.collection.isin(com).to_numpy(), label="두 시대 공통 기전만",
                                     note=f"기전 {len(com)}개")
    out["rank_pro_confirmed"] = dict(mask=games["rank_pro_confirmed"].to_numpy(dtype=bool),
                                     label="두 대국자 모두 프로 단위 확인", note="")
    return out


def cached(path, force, fn):
    if path.exists() and not force:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    res = fn()
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return res


# ============================================================ P1
def run_p1(cfg, ids, years, mask, pre, T, cond: str, N: int | None = None) -> dict:
    smp, c1 = cfg["sampling"], cfg["p1"]
    yrs, P = years[mask], ids[mask]
    counts = pd.Series(yrs).value_counts()
    if N is None:
        N, _ = choose_n_per_year(counts, range(pre[0], T + 1), smp["n_cap"], smp["n_frac"])
    base = cond == "baseline"
    tag = "p1" if base else f"p1|{cond}"
    Y = list(range(pre[0], T + 1))
    prof = yearly_profiles(P, yrs, Y, N, smp["B"], cfg.seed, tag=tag)
    Hb = prof["H_cond"].mean(1)
    c_prev = prof["c_prev"].mean(1)
    unrel = c_prev > c1["reliability_c"]
    ks = np.arange(1, K_P1 + 1)
    ok_k = ~unrel[:, 1:].any(0)
    k_star = int(ks[ok_k].max()) if ok_k[0] else 0
    if k_star and not ok_k[:k_star].all():
        k_star = int(np.argmin(ok_k))
    Ya = np.asarray(Y)
    contrasts = {f"boundary_{b}": range(b, T + 1) for b in cfg["boundaries"]}
    ep = cfg["eras"]["early_post"]
    contrasts["early_post"] = range(ep[0], ep[1] + 1)
    contrasts["late_post"] = range(ep[1] + 1, T + 1)
    rows = []
    for name, post_years in contrasts.items():
        pm, qm = np.isin(Ya, pre), np.isin(Ya, list(post_years))
        rng = rng_for(cfg.seed, "p1", "boot", "H", name) if base else rng_for(cfg.seed, "p1", cond, "boot", "H", name)
        d, lo, hi = year_boot_diff(Hb[pm], Hb[qm], smp["n_boot_years"], rng)
        p = year_perm_p(Hb[pm], Hb[qm])
        for k in ks:
            rows.append(dict(contrast=name, metric="H", k=int(k), delta=d[k], lo=lo[k], hi=hi[k], p_perm=p[k]))
    era = pd.DataFrame(rows)
    v = h1_verdict(era, k_star, cfg["boundaries"], f"boundary_{cfg['eras']['post_start']}")
    return dict(N=int(N), k_star=k_star, era=era, verdict=v, n_games=int(mask.sum()),
                n_games_analysis=int(np.isin(yrs, pre + list(range(cfg["eras"]["post_start"], T + 1))).sum()))


# ============================================================ P2a
def run_p2a(cfg, cols, years, mask, pre, post, T, cond: str, N: int | None = None) -> dict:
    smp, c2 = cfg["sampling"], cfg["p2"]
    ks = list(c2["ks"])
    cols, yrs = cols[mask], years[mask]
    counts = pd.Series(yrs).value_counts()
    if N is None:
        N, _ = choose_n_per_year(counts, range(pre[0], T + 1), smp["n_cap"], smp["n_frac"])
    M = N * len(pre)
    B, r_fit = smp["B"], c2["r_fit"]
    n_min = float(min(c2["heaps_nmin"], M // 6))
    n_grid = np.unique(np.round(np.logspace(np.log10(n_min), np.log10(M), 15)))
    base = cond == "baseline"
    rng = rng_for(cfg.seed, "p2", "perms") if base else rng_for(cfg.seed, "p2", cond, "perms")
    perms = {y: [rng.permutation(np.flatnonzero(yrs == y)) for _ in range(B)] for y in range(pre[0], T + 1)}
    S = {e: np.stack([sample_stats(cols, group_sample(perms, g, M, r), r_fit, n_grid, n_min) for r in range(B)])
         for e, g in (("pre", pre), ("post", post))}
    bstats = {}
    for b in cfg["boundaries"]:
        if b == cfg["eras"]["post_start"]:
            continue
        post_b = list(range(b, T + 1))
        bstats[b] = np.stack([sample_stats(cols, group_sample(perms, post_b, M, r), r_fit, n_grid, n_min) - S["pre"][r]
                              for r in range(min(30, B))])
    obs, p_perm, n_rel = year_permutation_test(cols, perms, pre, post, M, r_fit, n_grid, n_min, R=5,
                                               n_workers=cfg.workers)
    v = p2a_verdict(S["post"] - S["pre"], p_perm, bstats, S["pre"][:, :, 2].mean(0), S["post"][:, :, 2].mean(0), ks)
    return dict(N=int(N), M=int(M), verdict=v, n_games=int(mask.sum()))


# ============================================================ P3
def year_means(df, cols, years):
    return df.groupby("year")[cols].mean().reindex(years).to_numpy()


def run_p3(cfg, summ, diags, mask, pre, post, cond: str, with_energy: bool, fa_cols=FA) -> dict:
    c3, smp = cfg["p3"], cfg["sampling"]
    base = cond in ("baseline", "sigma_1.5")
    sub = summ[mask]
    Ypre, Ypost = year_means(sub, fa_cols, pre), year_means(sub, fa_cols, post)
    rng = rng_for(cfg.seed, "p3", "boot") if base else rng_for(cfg.seed, "p3", cond, "boot")
    d, lo, hi = year_boot_diff(Ypre, Ypost, smp["n_boot_years"], rng)
    p = year_perm_p(Ypre, Ypost)
    ph = holm(p)
    fa = pd.DataFrame(dict(feature=fa_cols, delta=d, lo=lo, hi=hi, p_year=p, p_holm=ph,
                           std_effect=d / sub[np.isin(sub.year, pre + post)][fa_cols].std().to_numpy()))
    # Betti L2 (same construction as scripts/30_p3_tda.py)
    years_all = summ["year"].to_numpy().astype(int)
    an_rows = np.flatnonzero(mask & np.isin(years_all, pre + post))
    rng = rng_for(cfg.seed, "p3", "grid") if base else rng_for(cfg.seed, "p3", cond, "grid")
    gsel = rng.choice(an_rows, size=min(5000, an_rows.size), replace=False)
    grids = {f: betti_grid([diags[i] for i in gsel], f, tuple(c3["betti_quantiles"]), c3["n_thresholds"])
             for f in ("phi", "neg")}
    yy_all = pre + post
    fb = []
    for key in KEYS:
        grid = grids[key.split("_")[0]]
        C = betti_curves([diags[i] for i in an_rows], key, grid)
        yy = years_all[an_rows]
        Yc = np.stack([C[yy == y].mean(0) for y in yy_all])
        dt = grid[1] - grid[0]
        A, Bm = Yc[: len(pre)], Yc[len(pre):]
        obs = float(np.sqrt(((Bm.mean(0) - A.mean(0)) ** 2).sum() * dt))
        tot = Yc.sum(0)
        vals = []
        for combo in itertools.combinations(range(len(yy_all)), len(pre)):
            s_pre = Yc[list(combo)].sum(0)
            dm = (tot - s_pre) / len(post) - s_pre / len(pre)
            vals.append(np.sqrt((dm ** 2).sum() * dt))
        fb.append(dict(feature=key, L2=obs, p_year=float((np.asarray(vals) >= obs - 1e-12).mean())))
    fb = pd.DataFrame(fb)
    fb["p_holm"] = holm(fb.p_year.to_numpy())
    energy = None
    if with_energy:
        rng = rng_for(cfg.seed, "p3", cond, "energy_sample")
        rows = []
        for yrs in (pre, post):
            alloc = allocate(c3["w1_per_era"], list(yrs))
            for y in yrs:
                idx = np.flatnonzero(mask & (years_all == y))
                rows.append(rng.choice(idx, size=alloc[y], replace=False))
        rows = np.concatenate(rows)
        mats = w1_matrices({k: [diags[i][k][0] for i in rows] for k in KEYS}, cfg.workers)
        E, p_e, n_rel = energy_year_block_test(sum(mats.values()), years_all[rows], pre, post)
        energy = dict(E=E, p_year=p_e, n_relabelings=n_rel)
    sig_fa = fa[(fa.p_holm < 0.05)].feature.tolist()
    sig_fb = fb[(fb.p_holm < 0.05)].feature.tolist()
    v = h3_verdict(energy["p_year"] if energy else None, {}, sig_fa, sig_fb)
    return dict(fa=fa, fb=fb, energy=energy, verdict=v, n_pre=int(np.isin(years_all[mask], pre).sum()),
                n_post=int(np.isin(years_all[mask], post).sum()))


# ============================================================ P4
def run_p4(cfg, feats, keep_ids: set | None, pre, post, cond: str) -> dict:
    c4 = cfg["p4"]
    moves = c4["moves"]
    elig = feats[moves[0]][["game_id", "year"]]
    sel = elig.year.isin(pre + post)
    if keep_ids is not None:
        sel &= elig.game_id.isin(keep_ids)
    rng = rng_for(cfg.seed, "p4", "cohort") if cond == "baseline" else rng_for(cfg.seed, "p4", "cohort", cond)
    coh, per_year = make_cohort(elig[sel].reset_index(drop=True), pre, post, rng)
    y, years = coh["label"].to_numpy(), coh["year"].to_numpy()
    splits = cv_splits(years, c4["n_splits"], 1, cfg.seed)
    rows = []
    for n in moves:
        X = feats[n].set_index("game_id").loc[coh["game_id"], FEATURE_COLS].to_numpy(dtype=float)
        for model in ("LR", "RF"):
            for rep, fold, tr, te in splits:
                auc, _ = fit_auc(model, X, y, tr, te, cfg.seed + 1000 * rep + fold, c4["rf_trees"])
                rows.append(dict(features="F2+F3", model=model, pos=n, repeat=rep, fold=fold, auc=auc))
    cv = pd.DataFrame(rows)
    v = h4_verdict(cv, 1.0 / (c4["n_splits"] - 1))
    return dict(cv=cv, verdict=v, per_year=per_year, n_pre=int((y == 0).sum()), n_post=int((y == 1).sum()))


# ============================================================ main
P1_CONDS = ["baseline", "japan_domestic", "komi_6.5", "players_both_eras", "common_collections",
            "rank_pro_confirmed", "N_500", "N_1000"]
P4_CONDS = ["baseline", "japan_domestic", "players_both_eras", "rank_pro_confirmed", "boundary_2016", "boundary_2017"]


def redraw_figures(P, rdir) -> None:
    """--fig-only: redraw fig_robust_p1 and fig_robust_p4 from the per-condition caches, writing no tables."""
    def load(name):
        with open(rdir / f"{name}.pkl", "rb") as fh:
            return pickle.load(fh)
    R1 = {c: load(f"p1_{c}") for c in P1_CONDS}
    R4 = {c: load(f"p4_{c}") for c in P4_CONDS}
    pl.setup()
    fig_p1(P, R1, None)
    fig_p4(P, R4, None)
    print("redrew fig_robust_p1, fig_robust_p4 from", rdir)


def main() -> None:
    cfg, ns = cli(__doc__, [(("--fig-only",), dict(action="store_true", help="redraw the figures from the caches"))])
    P, eras, smp = cfg.paths, cfg["eras"], cfg["sampling"]
    t0 = time.time()
    rdir = P.interim / "robust"
    rdir.mkdir(exist_ok=True)
    if ns.fig_only:
        return redraw_figures(P, rdir)
    pref = pd.read_parquet(P.processed / "prefixes.parquet", columns=["game_id", "year"] +
                           [f"p{k:02d}" for k in range(1, max(K_P1, max(cfg["p2"]["ks"])) + 1)])
    games = pd.read_parquet(P.processed / "games.parquet", columns=["game_id", "year", "black", "white", "komi",
                                                                     "collection", "is_international",
                                                                     "rank_pro_confirmed"])
    games = games.set_index("game_id").loc[pref.game_id].reset_index()
    years = pref["year"].to_numpy().astype(int)
    T = last_complete_year(pd.Series(years).value_counts().sort_index(), eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))
    conds = conditions(cfg, games, pre, post, T)
    for k, c in conds.items():
        print(f"condition {k}: {c['label']} - {int(c['mask'].sum()):,} games {c['note']}")
    main_json = {h: json.loads((P.results / f"p{i}.json").read_text(encoding="utf-8")) for i, h in
                 ((1, "H1"), (2, "H2"), (3, "H3"), (4, "H4"))}

    # ---------------- H1 / P1
    ids = pref[[f"p{k:02d}" for k in range(1, K_P1 + 1)]].to_numpy()
    R1 = {}
    for c in P1_CONDS:
        mask = conds["baseline" if c.startswith("N_") else c]["mask"]
        N = int(c.split("_")[1]) if c.startswith("N_") else None
        R1[c] = cached(rdir / f"p1_{c}.pkl", cfg.force, lambda: run_p1(cfg, ids, years, mask, pre, T, c, N))
        print(f"P1 {c}: N={R1[c]['N']} k*={R1[c]['k_star']} -> {R1[c]['verdict']['verdict_text']} "
              f"({time.time() - t0:.0f}s)")
    mj = main_json["H1"]
    b = R1["baseline"]["era"].query("contrast == 'boundary_2018'").set_index("k")
    assert all(abs(b.loc[k, "delta"] - mj["delta_H_by_k"][str(k)]) < 1e-9 for k in range(1, 7)), "P1 baseline mismatch"
    assert R1["baseline"]["verdict"]["verdict"] == mj["verdict"], "H1 baseline verdict mismatch"

    # ---------------- H2 / P2a
    cols = pref[[f"p{k:02d}" for k in cfg["p2"]["ks"]]].to_numpy()
    p2_conds = ["baseline", "japan_domestic", "rank_pro_confirmed", "N_500", "N_1000"]
    R2 = {}
    for c in p2_conds:
        mask = conds["baseline" if c.startswith("N_") else c]["mask"]
        N = int(c.split("_")[1]) if c.startswith("N_") else None
        R2[c] = cached(rdir / f"p2a_{c}.pkl", cfg.force, lambda: run_p2a(cfg, cols, years, mask, pre, post, T, c, N))
        print(f"P2a {c}: N={R2[c]['N']} -> {R2[c]['verdict']['verdict_text']} ({time.time() - t0:.0f}s)")
    m2 = main_json["H2"]
    for k in (4, 6):
        for nm in ("alpha", "beta"):
            assert abs(R2["baseline"]["verdict"]["detail"][k][nm]["p_perm"] - m2["detail"][str(k)][nm]["p_perm"]) < 1e-9, \
                "P2a baseline mismatch"

    # ---------------- H3 / P3
    c3 = cfg["p3"]
    R3 = {}
    summ, diags = diagrams_cached(P, c3["n"], c3["sigma"], c3["taus"], cfg.workers, False)
    m3 = {c: pd.Series(conds[c]["mask"], index=games.game_id.to_numpy()).loc[summ.game_id].to_numpy() for c in conds}
    assert all(len(v) == len(summ) for v in m3.values())
    for c, kw in (("baseline", {}), ("japan_domestic", dict(with_energy=True)),
                  ("rank_pro_confirmed", dict(with_energy=True)), ("tau_1.0", dict(fa_cols=FA_TAU1)),
                  ("boundary_2016", dict(post=list(range(2016, T + 1)))),
                  ("boundary_2017", dict(post=list(range(2017, T + 1))))):
        mask = m3.get(c, m3["baseline"])
        post_c = kw.pop("post", post)
        R3[c] = cached(rdir / f"p3_{c}.pkl", cfg.force,
                       lambda: run_p3(cfg, summ, diags, mask, pre, post_c, c, kw.get("with_energy", False),
                                      kw.get("fa_cols", FA)))
        print(f"P3 {c}: {R3[c]['verdict']['verdict_text']} ({time.time() - t0:.0f}s)")
    for s in c3["sigmas"]:
        if s == c3["sigma"]:
            continue
        c = f"sigma_{s:g}"

        def _run(s=s, c=c):
            sm, dg = diagrams_cached(P, c3["n"], s, c3["taus"], cfg.workers, False)
            return run_p3(cfg, sm, dg, np.ones(len(sm), dtype=bool), pre, post, c, False)

        R3[c] = cached(rdir / f"p3_{c}.pkl", cfg.force, _run)
        print(f"P3 {c}: {R3[c]['verdict']['verdict_text']} ({time.time() - t0:.0f}s)")
    p3_main = pd.read_csv(P.tables / "table_p3_tests.csv")
    fb_main = p3_main[p3_main.family == "F_B"].set_index("feature")
    assert np.allclose(R3["baseline"]["fb"].set_index("feature").loc[KEYS, "L2"], fb_main.loc[KEYS, "obs"]), \
        "P3 baseline mismatch"

    # ---------------- H4 / P4
    c4 = cfg["p4"]
    feats = {n: features_cached(P, n, c3["sigma"], c3["taus"], c4["phi_eps"], cfg.workers, (pre[0], T),
                                c4["min_moves"]) for n in c4["moves"]}
    gid = games.game_id
    R4 = {}
    for c, keep, post_c in (("baseline", None, post),
                            ("japan_domestic", set(gid[conds["japan_domestic"]["mask"]]), post),
                            ("players_both_eras", set(gid[conds["players_both_eras"]["mask"]]), post),
                            ("rank_pro_confirmed", set(gid[conds["rank_pro_confirmed"]["mask"]]), post),
                            ("boundary_2016", None, list(range(2016, T + 1))),
                            ("boundary_2017", None, list(range(2017, T + 1)))):
        R4[c] = cached(rdir / f"p4_{c}.pkl", cfg.force, lambda: run_p4(cfg, feats, keep, pre, post_c, c))
        print(f"P4 {c}: {R4[c]['verdict']['verdict_text']} ({time.time() - t0:.0f}s)")

    report(cfg, P, conds, R1, R2, R3, R4, main_json, t0)


# ============================================================ report
COND_LABEL = {"N_500": "연도별 표본 N = 500", "N_1000": "연도별 표본 N = 1,000", "tau_1.0": "막대 길이 기준 τ = 1.0",
              "boundary_2016": "시대 경계 2016(post = 2016–T)", "boundary_2017": "시대 경계 2017(post = 2017–T)",
              "sigma_1": "영향력 폭 σ = 1.0", "sigma_2": "영향력 폭 σ = 2.0"}


COND_EN = {"baseline": "Baseline (full data)", "japan_domestic": "Japanese domestic events only",
           "komi_6.5": "Komi 6.5 only", "players_both_eras": "Players active in both eras",
           "common_collections": "Events present in both eras", "rank_pro_confirmed": "Pro ranks confirmed",
           "N_500": "N = 500 per year", "N_1000": "N = 1,000 per year", "boundary_2016": "Boundary 2016",
           "boundary_2017": "Boundary 2017"}


def label_of(conds, c):
    return conds[c]["label"] if c in conds else COND_LABEL.get(c, c)


def report(cfg, P, conds, R1, R2, R3, R4, main_json, t0):
    rows, vrows = [], []
    for r in R3.values():  # re-derive H3 wording from the cached test results (wording fixed after the first run)
        r["verdict"] = h3_verdict(r["energy"]["p_year"] if r["energy"] else None, {},
                                  r["fa"][r["fa"].p_holm < 0.05].feature.tolist(),
                                  r["fb"][r["fb"].p_holm < 0.05].feature.tolist())
    # H1: track k = 1..6 at the main boundary
    bm = R1["baseline"]["era"].query("contrast == 'boundary_2018'").set_index("k")
    for c, r in R1.items():
        e = r["era"].query("contrast == 'boundary_2018'").set_index("k")
        for k in range(1, 7):
            mrow, crow = bm.loc[k], e.loc[k]
            msig = mrow.p_perm < 0.05 and (mrow.lo > 0 or mrow.hi < 0)
            csig = crow.p_perm < 0.05 and (crow.lo > 0 or crow.hi < 0)
            rows.append(dict(hypothesis="H1", condition=c, condition_label=label_of(conds, c), effect=f"Δ엔트로피 k = {k}",
                             main=mrow.delta, value=crow.delta, lo=crow.lo, hi=crow.hi, p=crow.p_perm, N=r["N"],
                             status=status(direction(msig, mrow.delta), csig, crow.delta, reliable=k <= r["k_star"])))
        vrows.append(dict(hypothesis="H1", condition=c, condition_label=label_of(conds, c), N=r["N"],
                          verdict=r["verdict"]["verdict"], verdict_text=r["verdict"]["verdict_text"],
                          verdict_changed=r["verdict"]["verdict"] != R1["baseline"]["verdict"]["verdict"],
                          note=f"k* = {r['k_star']}"))
    # H2 (P2a): alpha, beta at k = 4, 6
    dm = R2["baseline"]["verdict"]["detail"]
    for c, r in R2.items():
        d = r["verdict"]["detail"]
        for k in (4, 6):
            for nm, lab in (("alpha", "Zipf α"), ("beta", "Heaps β")):
                mr, cr = dm[k][nm], d[k][nm]
                rows.append(dict(hypothesis="H2", condition=c, condition_label=label_of(conds, c),
                                 effect=f"Δ{lab} k = {k}", main=mr["delta"], value=cr["delta"], lo=cr["lo"], hi=cr["hi"],
                                 p=cr["p_perm"], N=r["N"],
                                 status=status(direction(mr["significant"], mr["delta"]), cr["significant"], cr["delta"],
                                               reliable=k in r["verdict"]["reliable_ks"])))
        vrows.append(dict(hypothesis="H2 (P2a)", condition=c, condition_label=label_of(conds, c), N=r["N"],
                          verdict=r["verdict"]["verdict"], verdict_text=r["verdict"]["verdict_text"],
                          verdict_changed=r["verdict"]["verdict"] != R2["baseline"]["verdict"]["verdict"],
                          note=f"신뢰 가능 k = {r['verdict']['reliable_ks']}"))
    # H3: F_A (Holm) and F_B per feature, energy where run
    fam = R3["baseline"]
    for c, r in R3.items():
        for part, key, pcol in (("fa", "feature", "p_holm"), ("fb", "feature", "p_holm")):
            mt = fam[part].set_index(key)
            ct = r[part].reset_index(drop=True)
            for i, cr in ct.iterrows():
                mkey = cr[key].replace("count_tau1", "count_tau0.5")
                mr = mt.loc[mkey]
                eff_m = mr["delta"] if part == "fa" else mr["L2"]
                eff_c = cr["delta"] if part == "fa" else cr["L2"]
                if part == "fb":  # L2 is unsigned: a significant L2 counts as direction +1
                    st = status(int(mr[pcol] < 0.05), cr[pcol] < 0.05, 1.0)
                else:
                    st = status(direction(mr[pcol] < 0.05, eff_m), cr[pcol] < 0.05, eff_c)
                rows.append(dict(hypothesis="H3", condition=c, condition_label=label_of(conds, c),
                                 effect=("요약량 " if part == "fa" else "Betti L² ") + cr[key], main=eff_m, value=eff_c,
                                 lo=cr.get("lo", np.nan), hi=cr.get("hi", np.nan), p=cr[pcol], N=np.nan, status=st))
        if r["energy"]:
            me = main_json["H3"]
            rows.append(dict(hypothesis="H3", condition=c, condition_label=label_of(conds, c), effect="에너지 검정(1차)",
                             main=me["energy_stat"], value=r["energy"]["E"], lo=np.nan, hi=np.nan, p=r["energy"]["p_year"],
                             N=np.nan, status=status(0, r["energy"]["p_year"] < 0.05, 1.0)))
        vrows.append(dict(hypothesis="H3", condition=c, condition_label=label_of(conds, c), N=np.nan,
                          verdict=r["verdict"]["verdict"], verdict_text=r["verdict"]["verdict_text"],
                          verdict_changed=(r["verdict"]["verdict"] != main_json["H3"]["verdict"]) if r["energy"]
                          else (r["verdict"]["verdict"] != R3["baseline"]["verdict"]["verdict"]),
                          note=f"pre {r['n_pre']:,}국, post {r['n_post']:,}국"))
    # H4: AUC at each n, and the peak
    b4 = R4["baseline"]["verdict"]["models"]
    for c, r in R4.items():
        for m, mr in r["verdict"]["models"].items():
            rows.append(dict(hypothesis="H4", condition=c, condition_label=label_of(conds, c), effect=f"{m} 최고 AUC 위치",
                             main=b4[m]["peak_move"], value=mr["peak_move"], lo=mr["auc_peak_ci"][0], hi=mr["auc_peak_ci"][1],
                             p=mr["p_peak_vs_min"], N=np.nan,
                             status="결론 유지" if mr["peak_move"] == b4[m]["peak_move"] else "최고점 위치가 바뀜"))
            for n, a in mr["auc_by_move"].items():
                rows.append(dict(hypothesis="H4", condition=c, condition_label=label_of(conds, c), effect=f"{m} AUC n = {n}",
                                 main=b4[m]["auc_by_move"][n], value=a, lo=np.nan, hi=np.nan, p=np.nan, N=np.nan,
                                 status="기술값"))
        vrows.append(dict(hypothesis="H4", condition=c, condition_label=label_of(conds, c), N=np.nan,
                          verdict=r["verdict"]["verdict"], verdict_text=r["verdict"]["verdict_text"],
                          verdict_changed=r["verdict"]["verdict"] != R4["baseline"]["verdict"]["verdict"],
                          note=f"pre {r['n_pre']:,}국, post {r['n_post']:,}국, 5-fold 1회"))
    tab = pd.DataFrame(rows)
    tab.to_csv(P.tables / "table_robustness.csv", index=False)
    vt = pd.DataFrame(vrows)
    vt.to_csv(P.tables / "table_robustness_verdicts.csv", index=False)
    flips = tab[tab.status.str.contains("뒤집힘|바뀜")]
    write_json({
        "verdicts": vrows,
        "flips": flips.to_dict(orient="records"),
        "verdict_changes": vt[vt.verdict_changed].to_dict(orient="records"),
        "status_counts": {h: g.status.value_counts().to_dict() for h, g in tab.groupby("hypothesis")},
        "seconds": round(time.time() - t0, 1),
    }, P.results / "robustness.json")
    pl.setup()
    fig_p1(P, R1, conds)
    fig_p4(P, R4, conds)
    print(vt[["hypothesis", "condition", "verdict_text", "verdict_changed"]].to_string(index=False))
    print(f"\nflipped effects: {len(flips)}")
    if len(flips):
        print(flips[["hypothesis", "condition", "effect", "main", "value", "status"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


def fig_p1(P, R1, conds):
    order = list(R1)
    fig, axes = pl.plt.subplots(1, 6, figsize=(7.6, 3.6), sharey=True)
    yy = np.arange(len(order))[::-1]
    for j, ax in enumerate(axes):
        k = j + 1
        for i, c in enumerate(order):
            r = R1[c]["era"].query("contrast == 'boundary_2018'").set_index("k").loc[k]
            rel = k <= R1[c]["k_star"]
            sig = r.p_perm < 0.05 and (r.lo > 0 or r.hi < 0)
            col = pl.INK if rel else pl.AXIS
            ax.hlines(yy[i], r.lo, r.hi, color=col, lw=1.3)
            ax.scatter([r.delta], [yy[i]], s=22, zorder=3, c=col if sig else "white", edgecolors=col, lw=1.0)
        ax.axvline(0, color=pl.AXIS, lw=0.9)
        ax.set_title(f"k = {k}", loc="left", fontsize=8.5)
        ax.set_xlabel("Δ H (bits)", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(yy, [COND_EN.get(c, c) for c in order], fontsize=7)
    axes[0].set_ylabel("Condition", fontsize=8)
    fig.suptitle("H1 robustness: entropy change by depth under each condition", x=0.01, ha="left", fontsize=9.5)
    fig.text(0.01, -0.06, "Filled dot: CI excludes 0 and exact year-permutation p < 0.05. Grey: depth beyond the "
                          "condition's reliable depth k*. Each condition uses its own N per year (table_robustness).",
             fontsize=7, color=pl.INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    pl.save(fig, "fig_robust_p1", P.figures)


def fig_p4(P, R4, conds):
    fig, axes = pl.plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
    greys = [pl.INK, pl.INK2, "#8a8a8a", "#444444", "#a0a0a0", "#5a5a5a"]
    for ax, m in zip(axes, ("LR", "RF")):
        for i, (c, r) in enumerate(R4.items()):
            a = r["verdict"]["models"][m]["auc_by_move"]
            ax.plot(list(a), list(a.values()), ls=styles[i % 6], color=greys[i % 6], lw=1.4, marker="o", ms=3,
                    label=COND_EN.get(c, c))
        ax.axhline(0.5, color=pl.AXIS, lw=0.9, ls=":")
        ax.set_title({"LR": "Logistic regression", "RF": "Random forest"}[m], loc="left", fontsize=9)
        ax.set_xlabel("Move n")
        ax.set_xticks(list(a))
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Test ROC-AUC (5-fold CV)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("H4 robustness: era-classification AUC by move under each condition", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    pl.save(fig, "fig_robust_p4", P.figures)


if __name__ == "__main__":
    sys.exit(main())
