"""P4: era classification - cohort, CV splits, models, cross-fitted prefix LLR (F1), inference, importance.

Inference over repeated K-fold CV uses the Nadeau-Bengio corrected resampled t interval: fold
estimates share training games, so the naive t interval is too narrow. Variance factor
(1/J + n_test/n_train) with J = number of folds over all repeats, J - 1 degrees of freedom.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .sample import allocate


# ------------------------------------------------------------------ cohort and splits
def make_cohort(games: pd.DataFrame, pre: list[int], post: list[int], rng: np.random.Generator,
                per_year: int | None = None) -> tuple[pd.DataFrame, int]:
    """Year-balanced cohort with equal class sizes. `games` holds the eligible games (game_id, year).
    pre: per_year games from every pre year; post: the same total, split evenly over the post years.
    Default per_year: the largest value for which every quota fits, i.e. min(smallest pre year count,
    floor(smallest post year count * len(post) / len(pre))). Returns (cohort sorted by game_id, per_year)."""
    counts = games["year"].value_counts()
    if per_year is None:
        c_pre = int(counts.reindex(pre).fillna(0).min())
        c_post = int(counts.reindex(post).fillna(0).min())
        per_year = min(c_pre, c_post * len(post) // len(pre))
    total = per_year * len(pre)
    quota = {**{y: per_year for y in pre}, **allocate(total, post)}
    parts = []
    for y, k in quota.items():
        idx = np.flatnonzero(games["year"].to_numpy() == y)
        if k > idx.size:
            raise ValueError(f"year {y}: {idx.size} eligible games < quota {k}")
        parts.append(games.iloc[rng.choice(idx, size=k, replace=False)])
    coh = pd.concat(parts).sort_values("game_id").reset_index(drop=True)
    coh["label"] = coh["year"].isin(post).astype(int)
    return coh, per_year


def cv_splits(years: np.ndarray, n_splits: int, n_repeats: int, seed: int) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Repeated stratified K-fold, stratified by year (hence also by era). Same splits for every n."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    out = []
    for j, (tr, te) in enumerate(rskf.split(np.zeros(len(years)), years)):
        out.append((j // n_splits, j % n_splits, tr, te))
    return out


def make_model(kind: str, seed: int, trees: int = 500):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    if kind == "RF":
        return RandomForestClassifier(n_estimators=trees, n_jobs=-1, random_state=seed)
    raise ValueError(kind)


def fit_auc(kind: str, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int, trees: int = 500):
    m = make_model(kind, seed, trees).fit(X[tr], y[tr])
    return roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]), m


# ------------------------------------------------------------------ F1: prefix log-likelihood ratio
def prefix_llr(train_ids: np.ndarray, train_y: np.ndarray, eval_ids: np.ndarray, alpha: float) -> np.ndarray:
    """Per column k: log P_post(S_k) - log P_pre(S_k) under add-alpha smoothed prefix frequencies of the
    training rows. Vocabulary = prefixes seen in training + one bucket for unseen prefixes."""
    train_ids, eval_ids = np.atleast_2d(train_ids), np.atleast_2d(eval_ids)
    y = np.asarray(train_y, dtype=float)
    n1, n0 = y.sum(), len(y) - y.sum()
    out = np.empty(eval_ids.shape)
    for k in range(train_ids.shape[1]):
        u, inv = np.unique(train_ids[:, k], return_inverse=True)
        c1 = np.bincount(inv, weights=y, minlength=len(u))
        c0 = np.bincount(inv, minlength=len(u)) - c1
        V = len(u) + 1
        pos = np.clip(np.searchsorted(u, eval_ids[:, k]), 0, len(u) - 1)
        seen = u[pos] == eval_ids[:, k]
        e1 = np.where(seen, c1[pos], 0.0)
        e0 = np.where(seen, c0[pos], 0.0)
        out[:, k] = np.log((e1 + alpha) / (n1 + alpha * V)) - np.log((e0 + alpha) / (n0 + alpha * V))
    return out


def crossfit_llr(ids: np.ndarray, y: np.ndarray, strata: np.ndarray, tr: np.ndarray, te: np.ndarray,
                 alpha: float, inner: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """F1 without leakage. Test rows: LLR fitted on all training rows. Training rows: LLR fitted on the
    training rows outside their own inner fold (cross-fitting), so no row's feature uses its own label."""
    Xtr = np.empty((len(tr), ids.shape[1]))
    skf = StratifiedKFold(n_splits=inner, shuffle=True, random_state=seed)
    for a, b in skf.split(np.zeros(len(tr)), strata[tr]):
        Xtr[b] = prefix_llr(ids[tr[a]], y[tr[a]], ids[tr[b]], alpha)
    Xte = prefix_llr(ids[tr], y[tr], ids[te], alpha)
    return Xtr, Xte


# ------------------------------------------------------------------ inference and importance
def nb_interval(x: np.ndarray, test_train_ratio: float, level: float = 0.95) -> tuple[float, float, float, float]:
    """Nadeau-Bengio corrected resampled t: (mean, lo, hi, two-sided p for mean = 0) of per-fold values x."""
    x = np.asarray(x, dtype=float)
    J = x.size
    m = float(x.mean())
    se = float(np.sqrt((1.0 / J + test_train_ratio) * x.var(ddof=1)))
    if se == 0:
        return m, m, m, 0.0 if m != 0 else 1.0
    q = stats.t.ppf(0.5 + level / 2, J - 1)
    p = float(2 * stats.t.sf(abs(m) / se, J - 1))
    return m, m - q * se, m + q * se, p


def group_importance(model, X: np.ndarray, y: np.ndarray, groups: dict[str, list[int]], repeats: int,
                     rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Drop in test AUC when the columns of a group are permuted jointly (rows shuffled together, so
    correlations inside the group are kept). Returns {group: drops (repeats,)}."""
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for name, cols in groups.items():
        drops = np.empty(repeats)
        for r in range(repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            drops[r] = base - roc_auc_score(y, model.predict_proba(Xp)[:, 1])
        out[name] = drops
    return out
