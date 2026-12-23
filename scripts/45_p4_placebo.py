"""Post-hoc placebo test for P4 (added 2026-12-06, design fixed before running).

Question: is the AUC between pre-AI and post-AI years larger than the AUC between two groups of years
the same distance apart with no AI boundary between them? A classifier can tell apart almost any two
periods, because fashions drift every year. The placebo contrasts measure that ordinary drift.

Design
  For every pseudo-boundary b in 1995..2023: block A = years b-5..b-3 (label 0), block B = years b..b+2
  (label 1). The two years b-2, b-1 are dropped, as 2016-2017 are in the main analysis.
  b = 2018 is the AI contrast (2013-15 vs 2018-20). Clean placebos: both blocks before the transition
  (b + 2 <= 2015) or both after it (b - 5 >= 2018), i.e. b = 1995..2013 and b = 2023: 20 contrasts.
  The other b touch 2016-2017 or straddle the boundary; they are drawn but not used for inference.
  Extra contrasts with adjacent blocks: 2010-12 vs 2013-15, 2020-22 vs 2023-25.
  --gap g (default 2) sets the number of dropped years between the blocks: A = b-g-3..b-g-1. With
  --gap 0 the blocks are adjacent, the AI contrast is 2015-17 vs 2018-20 (block A then holds the
  transition years) and outputs get the suffix _gap0 (sensitivity run).
  Games: >= 150 moves (as P4), m games per year, m = floor(0.8 * smallest yearly count over 1990..T).
  Features and models as P4: F2 + F3 at every n of p4.moves with LR and RF; F1 (prefix LLR, k <= 8)
  with LR. 5-fold x 3 repeats stratified by year; Nadeau-Bengio intervals.
  Inference: p_placebo(model, n) = (1 + #{clean b: AUC_b >= AUC_2018}) / (1 + #clean b).
  At move n the AI contrast is "larger than ordinary drift" if p_placebo <= 0.05 (it beats all 20
  placebos) for both models, "for one model only" if for one, otherwise "not distinguishable".

Outputs
  <tables>/table_p4_placebo_cv.csv    one row per (contrast, features, model, n, repeat, fold)
  <tables>/table_p4_placebo_auc.csv   mean AUC and interval per (contrast, features, model, n)
  <tables>/table_p4_placebo_test.csv  AI contrast vs the placebo distribution per (features, model, n)
  <figures>/fig_p4_placebo, fig_p4_placebo_timeline
  <results>/p4_placebo.json
  <interim>/p4_feat_n*_y1990-2009.parquet   features of the 1990-2009 games (boards are stored from 2010 only)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from goera import plotting as pl
from goera.classify import crossfit_llr, cv_splits, make_model, nb_interval
from goera.config import cli, rng_for, write_json
from goera.features import FEATURE_COLS, features_cached, features_for_boards
from goera.parallel import make_pool
from goera.replay import replay_all
from goera.sample import last_complete_year

FIRST_YEAR = 1990
AI_B = 2018
EXTRA = {"adjacent_pre": ((2010, 2012), (2013, 2015)), "adjacent_post": ((2020, 2022), (2023, 2025))}
MODELS = ("LR", "RF")


# ------------------------------------------------------------------ features of the early years
def early_features(P, moves, years, min_moves, sigma, taus, eps, workers, force) -> dict[int, pd.DataFrame]:
    """F2 + F3 at every n for the games of `years` with >= min_moves moves. boards.parquet only holds
    games from 2010, so these games are replayed here (same replay code as 02_clean)."""
    caches = {n: P.interim / f"p4_feat_n{n}_s{sigma:g}_e{eps:g}_m{min_moves}_y{years[0]}-{years[1]}.parquet"
              for n in moves}
    if not force and all(c.exists() for c in caches.values()):
        return {n: pd.read_parquet(c) for n, c in caches.items()}
    g = pd.read_parquet(P.processed / "games.parquet", columns=["game_id", "year", "n_moves", "moves"])
    g = g[(g.year >= years[0]) & (g.year <= years[1]) & (g.n_moves >= min_moves)]
    g = g.sort_values("game_id").reset_index(drop=True)
    snaps = replay_snapshots(g, moves, workers)
    out = {}
    for n in moves:
        blobs = [snaps[gid][n][0] for gid in g.game_id]
        caps = np.array([snaps[gid][n][1] for gid in g.game_id])
        F = features_for_boards(blobs, caps, sigma, taus, eps, workers)
        F.insert(0, "year", g.year.to_numpy())
        F.insert(0, "game_id", g.game_id.to_numpy())
        F.to_parquet(caches[n], index=False)
        out[n] = F
    return out


def replay_snapshots(g: pd.DataFrame, moves, workers) -> dict:
    items = [(gid, np.asarray(m).astype(int).tolist(), True) for gid, m in zip(g.game_id, g.moves)]
    res = replay_all(items, moves, 0, workers)
    bad = [r[0] for r in res if r[1] is not None]
    if bad:
        raise RuntimeError(f"{len(bad)} games failed to replay, e.g. {bad[:3]}")
    return {r[0]: r[3] for r in res}


def check_replay(P, moves, sigma, taus, eps, workers, feats_2010) -> None:
    """The replay path above must reproduce the cached P4 features of 2010+ games exactly."""
    ref = feats_2010[moves[0]]
    ids = ref["game_id"].iloc[:300]
    g = pd.read_parquet(P.processed / "games.parquet", columns=["game_id", "year", "moves"])
    g = g[g.game_id.isin(ids)].sort_values("game_id").reset_index(drop=True)
    snaps = replay_snapshots(g, moves, workers)
    for n in moves:
        F = features_for_boards([snaps[gid][n][0] for gid in g.game_id],
                                np.array([snaps[gid][n][1] for gid in g.game_id]), sigma, taus, eps, 1)
        R = feats_2010[n].set_index("game_id").loc[g.game_id, FEATURE_COLS].to_numpy(dtype=float)
        if not np.allclose(F[FEATURE_COLS].to_numpy(dtype=float), R, atol=1e-9):
            raise RuntimeError(f"replayed features differ from the P4 cache at n = {n}")
    print(f"replay check: 300 games of 2010+ reproduce the P4 feature cache at every n")


# ------------------------------------------------------------------ contrasts and cohorts
def contrasts(T: int, transition: tuple[int, int], gap: int) -> list[dict]:
    out = []
    for b in range(FIRST_YEAR + gap + 3, T - 2 + 1):
        A, B = (b - gap - 3, b - gap - 1), (b, b + 2)
        if b == AI_B:
            kind = "ai"
        elif B[1] < transition[0] or A[0] > transition[1]:
            kind = "placebo"
        else:
            kind = "transition"
        out.append(dict(name=f"b{b}", b=b, A=A, B=B, kind=kind))
    if gap == 2:
        for name, (A, B) in EXTRA.items():
            out.append(dict(name=name, b=B[0], A=A, B=B, kind="extra"))
    return out


def cohort(elig: pd.DataFrame, c: dict, m: int, seed: int) -> pd.DataFrame:
    parts = []
    for lab, (y0, y1) in ((0, c["A"]), (1, c["B"])):
        for y in range(y0, y1 + 1):
            idx = np.flatnonzero(elig["year"].to_numpy() == y)
            rng = rng_for(seed, "placebo", "cohort", c["name"], y)
            parts.append(elig.iloc[rng.choice(idx, size=m, replace=False)].assign(label=lab))
    return pd.concat(parts).sort_values("game_id").reset_index(drop=True)


# ------------------------------------------------------------------ worker tasks
def _fit(kind, X, y, tr, te, seed, trees):
    if kind == "RF":  # one thread per worker: parallelism comes from the pool
        m = RandomForestClassifier(n_estimators=trees, n_jobs=1, random_state=seed)
    else:
        m = make_model(kind, seed)
    m.fit(X[tr], y[tr])
    return roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])


def _task(args) -> list[dict]:
    kind, name, pos, X, y, years, splits, seed, trees, alpha = args
    rows = []
    for rep, fold, tr, te in splits:
        s = seed + 1000 * rep + fold
        if kind == "board":
            for model in MODELS:
                rows.append(dict(contrast=name, features="F2+F3", model=model, pos=pos, repeat=rep, fold=fold,
                                 auc=_fit(model, X, y, tr, te, s, trees)))
        else:  # F1: X holds prefix ids
            Xtr, Xte = crossfit_llr(X, y, years, tr, te, alpha, 5, s)
            m = make_model("LR", seed).fit(Xtr, y[tr])
            rows.append(dict(contrast=name, features="F1", model="LR", pos=pos, repeat=rep, fold=fold,
                             auc=roc_auc_score(y[te], m.predict_proba(Xte)[:, 1])))
    return rows


# ------------------------------------------------------------------ inference
def placebo_tests(at: pd.DataFrame, cons: list[dict]) -> pd.DataFrame:
    kind = {c["name"]: c["kind"] for c in cons}
    rows = []
    for (fs, model, pos), g in at.groupby(["features", "model", "pos"], sort=False):
        g = g.set_index("contrast")
        ai = g.loc[f"b{AI_B}"]
        plc = g[[kind[c] == "placebo" for c in g.index]]["auc"]
        top = plc.idxmax()
        rows.append(dict(features=fs, model=model, pos=pos, auc_ai=ai.auc, ai_lo=ai.lo, ai_hi=ai.hi,
                         n_placebo=len(plc), placebo_median=plc.median(), placebo_max=plc.max(),
                         placebo_max_contrast=top, placebo_min=plc.min(),
                         n_placebo_ge_ai=int((plc >= ai.auc).sum()),
                         p_placebo=(1 + (plc >= ai.auc).sum()) / (1 + len(plc)),
                         excess_over_max=ai.auc - plc.max(), excess_over_median=ai.auc - plc.median()))
    return pd.DataFrame(rows)


def verdict_by_move(tests: pd.DataFrame) -> dict:
    k = int(tests.n_placebo.iloc[0])
    out = {}
    t = tests[tests.features == "F2+F3"]
    for pos, g in t.groupby("pos"):
        ok = {r.model: bool(r.p_placebo <= 0.05) for r in g.itertuples()}
        code = "larger" if all(ok.values()) else ("mixed" if any(ok.values()) else "not_distinguishable")
        r = g.set_index("model")
        text = {
            "larger": f"{pos}수째: AI 경계의 판별력이 위약 {k}개보다 모두 큼(LR {r.loc['LR', 'auc_ai']:.3f}, "
                      f"RF {r.loc['RF', 'auc_ai']:.3f}; 위약 최댓값 LR {r.loc['LR', 'placebo_max']:.3f}, "
                      f"RF {r.loc['RF', 'placebo_max']:.3f})",
            "mixed": f"{pos}수째: 한 모델에서만 AI 경계의 판별력이 위약 {k}개보다 모두 큼",
            "not_distinguishable": f"{pos}수째: AI 경계의 판별력이 평범한 시기 차이(위약)와 구별되지 않음"
                                   f"(LR {r.loc['LR', 'auc_ai']:.3f}, 위약 최댓값 {r.loc['LR', 'placebo_max']:.3f}; "
                                   f"RF {r.loc['RF', 'auc_ai']:.3f}, 위약 최댓값 {r.loc['RF', 'placebo_max']:.3f})",
        }[code]
        out[int(pos)] = dict(code=code, text=text, p_placebo={m: float(r.loc[m, "p_placebo"]) for m in MODELS})
    return out


def main() -> None:
    cfg, ns = cli(__doc__, [(("--fig-only",), dict(action="store_true", help="redraw from the saved tables")),
                            (("--gap",), dict(type=int, default=2, help="years dropped between the blocks"))])
    gap = ns.gap
    sfx = "" if gap == 2 else f"_gap{gap}"
    P, c4, c3, eras, smp = cfg.paths, cfg["p4"], cfg["p3"], cfg["eras"], cfg["sampling"]
    t0 = time.time()
    seed, workers = cfg.seed, cfg.workers
    moves, sigma, taus, eps = c4["moves"], c3["sigma"], c3["taus"], c4["phi_eps"]
    if ns.fig_only:
        pl.setup()
        at = pd.read_csv(P.tables / f"table_p4_placebo_auc{sfx}.csv")
        tests = pd.read_csv(P.tables / f"table_p4_placebo_test{sfx}.csv")
        m = json.loads((P.results / f"p4_placebo{sfx}.json").read_text(encoding="utf-8"))["design"]["games_per_year"]
        make_fig_by_move(P, at, tests, moves, m, gap, sfx)
        make_fig_timeline(P, at, moves, m, gap, sfx)
        return
    counts = pd.read_parquet(P.processed / "prefixes.parquet", columns=["year"])["year"].value_counts().sort_index()
    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    store_from = cfg["replay"]["store_from_year"]

    feats_new = {n: features_cached(P, n, sigma, taus, eps, workers, (store_from, T), c4["min_moves"], False)
                 for n in moves}
    check_replay(P, moves, sigma, taus, eps, workers, feats_new)
    feats_old = early_features(P, moves, (FIRST_YEAR, store_from - 1), c4["min_moves"], sigma, taus, eps,
                               workers, cfg.force)
    feats = {n: pd.concat([feats_old[n], feats_new[n]], ignore_index=True).set_index("game_id") for n in moves}
    print(f"features ready: {len(feats[moves[0]]):,} games of {FIRST_YEAR}-{T} ({time.time() - t0:.0f}s)")

    elig = feats[moves[0]][["year"]].reset_index()
    yc = elig["year"].value_counts().reindex(range(FIRST_YEAR, T + 1)).fillna(0)
    m = int(np.floor(smp["n_frac"] * yc.min()))
    print(f"m = {m} games per year (smallest year {int(yc.idxmin())}: {int(yc.min())} games)")
    cons = contrasts(T, tuple(eras["transition"]), gap)
    pcols = [f"p{k:02d}" for k in range(1, c4["prefix_k"] + 1)]
    pref = pd.read_parquet(P.processed / "prefixes.parquet", columns=["game_id"] + pcols).set_index("game_id")

    tasks, meta = [], []
    for c in cons:
        coh = cohort(elig, c, m, seed)
        y, years = coh["label"].to_numpy(), coh["year"].to_numpy()
        splits = cv_splits(years, c4["n_splits"], c4["n_repeats"], seed)
        for n in moves:
            X = feats[n].loc[coh["game_id"], FEATURE_COLS].to_numpy(dtype=float)
            tasks.append(("board", c["name"], n, X, y, years, splits, seed, c4["rf_trees"], None))
        ids = pref.loc[coh["game_id"], pcols].to_numpy()
        tasks.append(("prefix", c["name"], c4["prefix_k"], ids, y, years, splits, seed, 0, c4["prefix_alpha"]))
        meta.append(dict(**c, n_games=len(coh)))
    print(f"{len(cons)} contrasts ({sum(c['kind'] == 'placebo' for c in cons)} clean placebos), "
          f"{len(tasks)} tasks ({time.time() - t0:.0f}s)")

    rows = []
    with make_pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks), 1):
            rows.extend(r)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i} / {len(tasks)} tasks ({time.time() - t0:.0f}s)", flush=True)
    cv = pd.DataFrame(rows).sort_values(["contrast", "features", "model", "pos", "repeat", "fold"])
    cv.to_csv(P.tables / f"table_p4_placebo_cv{sfx}.csv", index=False)

    ratio = 1.0 / (c4["n_splits"] - 1)
    at = []
    info = {c["name"]: c for c in cons}
    for (con, fs, model, pos), g in cv.groupby(["contrast", "features", "model", "pos"], sort=False):
        mu, lo, hi, _ = nb_interval(g["auc"].to_numpy(), ratio)
        c = info[con]
        at.append(dict(contrast=con, kind=c["kind"], b=c["b"], A=f"{c['A'][0]}-{c['A'][1]}",
                       B=f"{c['B'][0]}-{c['B'][1]}", features=fs, model=model, pos=pos, auc=mu, lo=lo, hi=hi))
    at = pd.DataFrame(at)
    at.to_csv(P.tables / f"table_p4_placebo_auc{sfx}.csv", index=False)
    tests = placebo_tests(at, cons)
    tests.to_csv(P.tables / f"table_p4_placebo_test{sfx}.csv", index=False)
    vb = verdict_by_move(tests)
    f1 = tests[tests.features == "F1"].iloc[0]
    extra = {r.contrast: {"A": r.A, "B": r.B, "features": r.features, "model": r.model, "pos": int(r.pos),
                          "auc": float(r.auc)}
             for r in at[at.kind == "extra"].itertuples() if r.features == "F2+F3" and r.pos == moves[0]}

    write_json({
        "design": {"gap": gap, "blocks": f"A = b-{gap + 3}..b-{gap + 1} (label 0), B = b..b+2 (label 1), "
                                         f"{gap} year(s) dropped between them",
                   "ai_contrast": f"b = {AI_B}: {AI_B - gap - 3}-{AI_B - gap - 1} vs {AI_B}-{AI_B + 2}",
                   "clean_placebos": [c["b"] for c in cons if c["kind"] == "placebo"],
                   "games_per_year": m, "min_moves": c4["min_moves"], "years": [FIRST_YEAR, T],
                   "cv": f"{c4['n_splits']}-fold x {c4['n_repeats']} repeats, stratified by year",
                   "rule": "larger than ordinary drift at n if p_placebo <= 0.05 for both LR and RF"},
        "by_move": vb,
        "F1": {"auc_ai": float(f1.auc_ai), "placebo_max": float(f1.placebo_max),
               "placebo_median": float(f1.placebo_median), "p_placebo": float(f1.p_placebo)},
        "tests": tests.to_dict(orient="records"),
        "extra_contrasts_n10": extra,
        "seconds": round(time.time() - t0, 1),
    }, P.results / f"p4_placebo{sfx}.json")

    pl.setup()
    make_fig_by_move(P, at, tests, moves, m, gap, sfx)
    make_fig_timeline(P, at, moves, m, gap, sfx)
    print(tests.round(3).to_string(index=False))
    for n, v in vb.items():
        print(v["text"])
    print(f"done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ figures
def years_text(bs) -> str:
    bs = sorted(int(b) for b in bs)
    runs, start = [], bs[0]
    for x, y in zip(bs, bs[1:] + [None]):
        if y != x + 1:
            runs.append(f"{start}–{x}" if x > start else f"{x}")
            if y is not None:
                start = y
    return ", ".join(runs)


def make_fig_by_move(P, at, tests, moves, m, gap=2, sfx=""):
    """Per model: the AI contrast at every n against the 20 clean placebo AUCs (strip of grey dots)."""
    fig, axes = pl.plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
    xs = np.arange(len(moves))
    rng = np.random.default_rng(0)
    for ax, model in zip(axes, MODELS):
        for i, n in enumerate(moves):
            plc = at[(at.kind == "placebo") & (at.features == "F2+F3") & (at.model == model) & (at.pos == n)]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(plc)), plc.auc, s=14, color=pl.AXIS, lw=0, zorder=2,
                       label=f"Placebo contrasts ({len(plc)}, no AI boundary)" if i == 0 else None)
        t = tests[(tests.features == "F2+F3") & (tests.model == model)].set_index("pos").loc[moves]
        ax.errorbar(xs, t.auc_ai, yerr=[t.auc_ai - t.ai_lo, t.ai_hi - t.auc_ai], color=pl.INK, lw=1.4,
                    capsize=0, zorder=3)
        beat = (t.p_placebo <= 0.05).to_numpy()
        ax.scatter(xs[beat], t.auc_ai[beat], s=46, color=pl.INK, zorder=4,
                   label=f"AI contrast {(AI_B - gap - 3) % 100:02d}–{(AI_B - gap - 1) % 100:02d} vs "
                         f"{AI_B % 100:02d}–{(AI_B + 2) % 100:02d}: above every placebo")
        if (~beat).any():
            ax.scatter(xs[~beat], t.auc_ai[~beat], s=46, facecolors="white", edgecolors=pl.INK, lw=1.3, zorder=4,
                       label="AI contrast: within the placebo range")
        ax.axhline(0.5, color=pl.AXIS, lw=0.9, ls=":")
        ax.set_xticks(xs, [str(n) for n in moves], fontsize=7.5)
        ax.set_xlabel("Move n (board after n moves)")
        ax.set_title({"LR": "Logistic regression", "RF": "Random forest"}[model], loc="left", fontsize=9)
    axes[0].set_ylabel("ROC-AUC, block A vs block B")
    h, lab = axes[1].get_legend_handles_labels()
    axes[1].legend(h, lab, fontsize=7, loc="upper right")
    fig.suptitle("Is the AI boundary sharper than ordinary drift between years the same distance apart?",
                 x=0.01, ha="left", fontsize=9.5, color=pl.INK)
    plc_b = at[at.kind == "placebo"].b.unique()
    fig.text(0.01, -0.07, f"Every contrast compares two 3-year blocks {gap + 3} years apart (A = b−{gap + 3}..b−{gap + 1}, "
                          f"B = b..b+2), {m} games of ≥ 150 moves per year, the same features (F2 + F3) and 5-fold × 3 "
                          f"CV as P4. Placebos (both blocks pre-AI or both post-AI): b = {years_text(plc_b)}. "
                          f"Error bar: 95% Nadeau–Bengio interval of the AI contrast.", fontsize=7, color=pl.INK2,
             wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    pl.save(fig, f"fig_p4_placebo{sfx}", P.figures)


def make_fig_timeline(P, at, moves, m, gap=2, sfx=""):
    """RF AUC against the pseudo-boundary b for a few n, and F1; the AI contrast is b = 2018."""
    fig, ax = pl.plt.subplots(figsize=(7.6, 3.4))
    sub = at[at.kind != "extra"]
    show = [n for n in (10, 30, 100, 150) if n in moves]
    shades = dict(zip(show, [pl.SEQ_BLUE[6], pl.SEQ_BLUE[4], pl.SEQ_BLUE[3], pl.SEQ_BLUE[2]]))
    tr = sub[sub.kind == "transition"].b
    ax.axvspan(tr.min() - 0.5, tr.max() + 0.5, color=pl.AQUA, alpha=0.08, lw=0, zorder=0)
    ax.text((tr.min() + tr.max()) / 2, 1.0, "contrasts touching 2016–17", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color=pl.INK2)
    ax.axvline(AI_B, color=pl.INK, lw=0.9, zorder=1)
    series = [(f"Board at move {n} (RF)", sub[(sub.features == "F2+F3") & (sub.model == "RF") & (sub.pos == n)],
               shades[n], "-") for n in show]
    series.append(("Opening prefixes k ≤ 8 (LR)", sub[sub.features == "F1"], pl.INK2, "--"))
    for label, t, col, ls in series:
        t = t.sort_values("b")
        ax.plot(t.b, t.auc, color=col, ls=ls, lw=1.5, marker="o", ms=3, label=label)
    ax.axhline(0.5, color=pl.AXIS, lw=0.9, ls=":")
    ax.set_xlabel("Pseudo-boundary b (first year of the later block); b = 2018 is the AI contrast")
    ax.set_ylabel("ROC-AUC, block A vs block B")
    ax.set_xlim(sub.b.min() - 0.8, sub.b.max() + 0.8)
    ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Era-classification AUC for every pseudo-boundary b", x=0.01, ha="left", fontsize=9.5,
                 color=pl.INK)
    fig.text(0.01, -0.06, f"Block A = b−{gap + 3}..b−{gap + 1}, block B = b..b+2, {m} games of ≥ 150 moves per year, 5-fold × 3 CV. "
                          f"Mean test AUC.", fontsize=7, color=pl.INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    pl.save(fig, f"fig_p4_placebo_timeline{sfx}", P.figures)


if __name__ == "__main__":
    sys.exit(main())
