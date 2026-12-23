"""Post-hoc checks of P1 (added 2026-12-06, after the main results).

(1) Entropy estimators. H(X_k | S_{k-1}) = H(S_k) - H(S_{k-1}) needs H(S_k), whose bias depends on
    m_k / N (distinct k-move sequences per game). The main P1 rule judged reliability by m_{k-1}/N, which
    admitted k = 6 although m_6 / N reaches 0.6. We re-estimate the yearly conditional entropies with
    four estimators (plug-in, Miller-Madow, jackknife, Chao-Shen) on yearly subsamples of N games
    (N = 250, 500, 1,032; B = 100) and test the era difference with the exact year permutation test.
    We also use era-pooled samples of 6,192 games (pre 1,032 x 6 years, post 774 x 8 years; B = 20),
    where m_6 / N is about 0.3. Pooling years adds between-year variation; it raises the entropy of the
    era whose years differ more, so it does not create a decrease.
(2) Exact JS test. T = JS(pooled "pre"-labelled years, pooled "post"-labelled years) on one N-game
    subsample per year, recomputed for each of the 3,003 relabelings of the 14 years. Repeated on
    B = 20 subsamples. The main P1 test permuted yearly JS values that had been computed against the
    actual pre baseline; this test recomputes everything under each relabeling.
(3) Diversity over time (for the comparison with Beheim 2025, whose claim is about diversity): mean
    conditional and joint entropy for pre (2010-15), early post (2018-20) and late post (2021-25).

Outputs: <tables>/table_p1_estimators.csv, table_p1_js_exact.csv; <results>/p1_checks.json
"""
from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import pandas as pd

from goera.config import cli, rng_for, write_json
from goera.sample import allocate, last_complete_year
from goera.stats import year_perm_p

K = 7
LN2 = np.log(2.0)
ESTIMATORS = ("plugin", "miller_madow", "jackknife", "chao_shen")


def _xlogx(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = x[pos] * np.log(x[pos])
    return out


def entropies(cnt: np.ndarray) -> dict[str, float]:
    """Entropy estimates in bits from a vector of type counts."""
    n = cnt.astype(float)
    N = n.sum()
    S = _xlogx(n).sum()
    h_plug = np.log(N) - S / N  # nats
    m = n.size
    h_mm = h_plug + (m - 1) / (2 * N)
    # jackknife: leave one game out; only the count of its type changes
    S_minus = S - _xlogx(n) + _xlogx(n - 1)
    h_minus = np.log(N - 1) - S_minus / (N - 1)
    h_jk = N * h_plug - (N - 1) / N * (n * h_minus).sum()
    # Chao-Shen: coverage-adjusted Horvitz-Thompson
    f1 = (n == 1).sum()
    if f1 == N:
        f1 = N - 1
    C = 1 - f1 / N
    pa = C * n / N
    h_cs = -(pa * np.log(pa) / (1 - (1 - pa) ** N)).sum()
    return {"plugin": h_plug / LN2, "miller_madow": h_mm / LN2, "jackknife": h_jk / LN2, "chao_shen": h_cs / LN2}


def cond_profile(P_sub: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Conditional entropies H(S_k) - H(S_{k-1}), k = 1..K, per estimator; and m_k / N."""
    N = len(P_sub)
    joint = {e: np.zeros(K + 1) for e in ESTIMATORS}
    c = np.zeros(K + 1)
    for k in range(1, K + 1):
        _, cnt = np.unique(P_sub[:, k - 1], return_counts=True)
        h = entropies(cnt)
        for e in ESTIMATORS:
            joint[e][k] = h[e]
        c[k] = cnt.size / N
    return {e: np.diff(joint[e]) for e in ESTIMATORS}, c[1:]


def js_bits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise JS divergence (bits) between count rows a and b (same columns)."""
    pa = a / a.sum(-1, keepdims=True)
    pb = b / b.sum(-1, keepdims=True)
    m = (pa + pb) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = np.where(pa > 0, pa * np.log2(pa / m), 0.0)
        tb = np.where(pb > 0, pb * np.log2(pb / m), 0.0)
    return 0.5 * ta.sum(-1) + 0.5 * tb.sum(-1)


def main() -> None:
    cfg, _ = cli(__doc__)
    P_, eras, smp = cfg.paths, cfg["eras"], cfg["sampling"]
    t0 = time.time()
    pref = pd.read_parquet(P_.processed / "prefixes.parquet", columns=["year"] + [f"p{k:02d}" for k in range(1, K + 1)])
    counts = pref["year"].value_counts().sort_index()
    T = last_complete_year(counts, eras["post_start"], smp["complete_year_frac"], eras["post_end"])
    pre = list(range(eras["pre"][0], eras["pre"][1] + 1))
    post = list(range(eras["post_start"], T + 1))
    years14 = pre + post
    ids = pref[[f"p{k:02d}" for k in range(1, K + 1)]].to_numpy()
    yrs = pref["year"].to_numpy()
    idx = {y: np.flatnonzero(yrs == y) for y in years14}
    N_main = int(np.floor(smp["n_frac"] * counts.reindex(range(pre[0], T + 1)).min()))
    rows, out = [], {"N_main": N_main}

    # ---- (1a) yearly subsamples at several N
    for N, B in ((250, 100), (500, 100), (N_main, 100)):
        H = {e: np.zeros((len(years14), K)) for e in ESTIMATORS}
        C = np.zeros((len(years14), K))
        for i, y in enumerate(years14):
            rng = rng_for(cfg.seed, "p1checks", N, y)
            acc = {e: np.zeros(K) for e in ESTIMATORS}
            cacc = np.zeros(K)
            for _ in range(B):
                hc, c = cond_profile(ids[rng.choice(idx[y], size=N, replace=False)])
                for e in ESTIMATORS:
                    acc[e] += hc[e]
                cacc += c
            for e in ESTIMATORS:
                H[e][i] = acc[e] / B
            C[i] = cacc / B
        npre = len(pre)
        for e in ESTIMATORS:
            d = H[e][npre:].mean(0) - H[e][:npre].mean(0)
            p = year_perm_p(H[e][:npre], H[e][npre:])
            for k in range(1, K + 1):
                rows.append(dict(design="yearly", N=N, estimator=e, k=k, delta=d[k - 1], p_perm=p[k - 1],
                                 pre=H[e][:npre, k - 1].mean(), post=H[e][npre:, k - 1].mean(),
                                 c_self_pre=C[:npre, k - 1].mean(), c_self_post=C[npre:, k - 1].mean(),
                                 c_self_max=C[:, k - 1].max()))
        print(f"yearly N = {N} done ({time.time() - t0:.0f}s)", flush=True)

    # ---- (1b) era-pooled samples of 6 * N_main games
    M = 6 * N_main
    Bp = 20
    pooled = {e: {"pre": [], "post": []} for e in ESTIMATORS}
    cpool = {"pre": [], "post": []}
    for b in range(Bp):
        rng = rng_for(cfg.seed, "p1checks", "pooled", b)
        for era, ys in (("pre", pre), ("post", post)):
            alloc = allocate(M, ys)
            sel = np.concatenate([rng.choice(idx[y], size=alloc[y], replace=False) for y in ys])
            hc, c = cond_profile(ids[sel])
            for e in ESTIMATORS:
                pooled[e][era].append(hc[e])
            cpool[era].append(c)
    for e in ESTIMATORS:
        a, q = np.array(pooled[e]["pre"]), np.array(pooled[e]["post"])
        d = q - a
        for k in range(1, K + 1):
            rows.append(dict(design="era_pooled", N=M, estimator=e, k=k, delta=d[:, k - 1].mean(),
                             delta_min=d[:, k - 1].min(), delta_max=d[:, k - 1].max(), p_perm=np.nan,
                             pre=a[:, k - 1].mean(), post=q[:, k - 1].mean(),
                             c_self_pre=np.mean(cpool["pre"], 0)[k - 1], c_self_post=np.mean(cpool["post"], 0)[k - 1],
                             c_self_max=max(np.max(cpool["pre"], 0)[k - 1], np.max(cpool["post"], 0)[k - 1])))
    est = pd.DataFrame(rows)
    est.to_csv(P_.tables / "table_p1_estimators.csv", index=False)
    print(f"pooled done ({time.time() - t0:.0f}s)", flush=True)

    # ---- (2) exact JS permutation test with the baseline recomputed under every relabeling
    combos = np.array(list(itertools.combinations(range(len(years14)), len(pre))))
    I = np.zeros((len(combos), len(years14)))
    I[np.arange(len(combos))[:, None], combos] = 1.0
    obs_row = int(np.flatnonzero((combos == np.arange(len(pre))).all(1))[0])
    js_rows = []
    for b in range(20):
        rng = rng_for(cfg.seed, "p1checks", "js", b)
        samp = {y: rng.choice(idx[y], size=N_main, replace=False) for y in years14}
        for k in range(1, 7):
            col = np.concatenate([ids[samp[y], k - 1] for y in years14])
            u, inv = np.unique(col, return_inverse=True)
            Cnt = np.zeros((len(years14), u.size))
            np.add.at(Cnt, (np.repeat(np.arange(len(years14)), N_main), inv), 1.0)
            pre_c = I @ Cnt
            post_c = Cnt.sum(0, keepdims=True) - pre_c
            Tall = js_bits(pre_c, post_c)
            t_obs = Tall[obs_row]
            js_rows.append(dict(draw=b, k=k, js_obs=t_obs, js_null_mean=Tall.mean(), js_null_max=np.delete(Tall, obs_row).max(),
                                p_exact=(Tall >= t_obs - 1e-12).mean()))
    jst = pd.DataFrame(js_rows)
    jst.to_csv(P_.tables / "table_p1_js_exact.csv", index=False)
    print(f"JS exact test done ({time.time() - t0:.0f}s)", flush=True)

    # ---- (3) diversity over time from the main P1 table (Miller-Madow, N_main, k <= 5)
    t1 = pd.read_csv(P_.tables / "table_p1.csv")
    early, late = [2018, 2019, 2020], [y for y in post if y >= 2021]
    div = []
    for k in range(1, 6):
        s = t1[t1.k == k].set_index("year")
        for col in ("H_mean", "H_joint_mean"):
            a, e_, l_ = s.loc[pre, col].mean(), s.loc[early, col].mean(), s.loc[late, col].mean()
            div.append(dict(k=k, measure="conditional" if col == "H_mean" else "joint", pre=a, early_post=e_,
                            late_post=l_, early_minus_pre=e_ - a, late_minus_pre=l_ - a))
    div = pd.DataFrame(div)

    summ = jst.groupby("k").agg(js_obs=("js_obs", "median"), null_mean=("js_null_mean", "median"),
                                null_max=("js_null_max", "median"), p_median=("p_exact", "median"),
                                p_max=("p_exact", "max"))
    write_json({"N_main": N_main, "pooled_size": M,
                "estimators": est.to_dict(orient="records"),
                "js_exact": summ.reset_index().to_dict(orient="records"),
                "diversity_over_time": div.to_dict(orient="records"),
                "seconds": round(time.time() - t0, 1)}, P_.results / "p1_checks.json")

    pd.set_option("display.width", 200)
    show = est[est.k >= 4].pivot_table(index=["design", "N", "k"], columns="estimator", values="delta").round(3)
    print(show.to_string())
    print(est[(est.design == "yearly") & (est.N == N_main)].pivot_table(index="k", columns="estimator", values="p_perm").round(4).to_string())
    print(est[est.estimator == "miller_madow"][["design", "N", "k", "c_self_pre", "c_self_post", "c_self_max"]].round(3).to_string(index=False))
    print(est[est.design == "era_pooled"].pivot_table(index="k", columns="estimator", values=["delta_min", "delta_max"]).round(3).to_string())
    print(summ.round(4).to_string())
    print(div.round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
