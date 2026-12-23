"""Pre-registered verdict rules (see README.md) as functions, and plain-language wording of the verdicts.

The rules are copies of the logic in scripts 10/20/30/40, kept here so that the robustness runs
(scripts/60_robustness.py) apply exactly the same rules. The robustness baseline run on the full
data reproduces the main results, which checks that the copies agree.

`verdict` values are machine codes of the rules (kept in JSON); people read `*_text` sentences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .classify import nb_interval


def _ks(ks) -> str:
    return "·".join(str(int(k)) for k in ks)


# ------------------------------------------------------------------ H1 (P1)
def h1_verdict(era: pd.DataFrame, k_star: int, boundaries, main_b: str) -> dict:
    """era: rows (contrast, metric='H', k, delta, lo, hi, p_perm). Same rule as scripts/10_p1_entropy.py."""
    eH = era[era.metric == "H"].set_index(["contrast", "k"])
    K1 = list(range(1, min(5, k_star) + 1))
    contrasts = set(eH.index.get_level_values(0))

    def sig(r, sign):
        return (r.p_perm < 0.05) and ((r.hi < 0) if sign < 0 else (r.lo > 0))

    dec, inc, transient = [], [], []
    for k in K1:
        r = eH.loc[(main_b, k)]
        other_neg = all(eH.loc[(f"boundary_{b}", k)].delta < 0 for b in boundaries)
        if sig(r, -1) and other_neg:
            dec.append(k)
        if sig(r, +1):
            inc.append(k)
        if "early_post" in contrasts and "late_post" in contrasts:
            re_, rl = eH.loc[("early_post", k)], eH.loc[("late_post", k)]
            if sig(re_, +1) and (rl.lo <= 0 <= rl.hi):
                transient.append(k)
    half = len(K1) / 2
    if not K1:
        verdict = "undetermined (k* = 0)"
    elif len(dec) > half and not inc:
        verdict = "supported (convergence)"
    elif len(transient) > half:
        verdict = "supported (transient rise, return)"
    elif dec or transient:
        verdict = "mixed"
    else:
        verdict = "rejected"
    out = dict(verdict=verdict, K1=K1, k_decrease=dec, k_increase=inc, k_transient=transient, k_star=k_star)
    out["verdict_text"] = h1_text(out)
    return out


def h1_text(v: dict) -> str:
    dec, inc, K1 = v["k_decrease"], v["k_increase"], v["K1"]
    code = v["verdict"]
    if code.startswith("undetermined"):
        return "판정 불가: 이 표본 크기에서는 신뢰할 수 있는 깊이가 없음"
    if code == "supported (convergence)":
        return f"지지됨: 초반 {_ks(K1)}번째 수 가운데 {_ks(dec)}번째 수에서 다양성이 줄었고, 늘어난 깊이는 없음"
    if code.startswith("supported (transient"):
        return (f"지지됨(일시적 변화): {_ks(v['k_transient'])}번째 수의 다양성이 2018–2020년에 늘었다가 "
                f"이후 AI 이전과 구별되지 않는 수준으로 돌아옴")
    if code == "mixed":
        s = f"일부 깊이에서만 지지됨: {_ks(dec)}번째 수는 다양성이 줄었지만"
        return s + (f", {_ks(inc)}번째 수는 오히려 늘었음" if inc else ", 나머지 깊이에서는 유의한 감소가 없음")
    s = f"지지되지 않음: 초반 {_ks(K1)}번째 수 어디에서도 다양성이 유의하게 줄지 않았음"
    return s + (f"({_ks(inc)}번째 수는 오히려 늘었음)" if inc else "")


# ------------------------------------------------------------------ H2 (P2a)
def p2a_verdict(D_main: np.ndarray, p_perm: np.ndarray, bstats: dict, c_pre: np.ndarray, c_post: np.ndarray,
                ks: list[int]) -> dict:
    """D_main: (B, len(ks), >=2) post - pre draws (alpha, beta); p_perm: (len(ks), 2); bstats: {b: (Bb, len(ks), >=2)}.
    Same rule as scripts/20_p2_powerlaw.py."""
    reliable = [k for j, k in enumerate(ks) if c_pre[j] <= 0.5 and c_post[j] <= 0.5]
    k2 = max(reliable) if reliable else None
    detail = {}
    for j, k in enumerate(ks):
        res = {}
        for m, name, div_sign in ((0, "alpha", -1), (1, "beta", +1)):
            v = D_main[:, j, m]
            lo, hi, p = np.percentile(v, 2.5), np.percentile(v, 97.5), p_perm[j, m]
            stable = all(np.sign(d[:, j, m].mean()) == np.sign(v.mean()) for d in bstats.values())
            sig = bool((p < 0.05) and (lo > 0 or hi < 0) and stable)
            direction = "diversify" if np.sign(v.mean()) == div_sign else "converge"
            res[name] = dict(delta=float(v.mean()), lo=float(lo), hi=float(hi), p_perm=float(p), sign_stable=bool(stable),
                             significant=sig, direction=direction)
        detail[int(k)] = res
    if k2 is None:
        verdict = "undetermined (no reliable k)"
    else:
        sig_dirs = {r["direction"] for r in detail[k2].values() if r["significant"]}
        verdict = {frozenset({"diversify"}): "supported", frozenset({"converge"}): "rejected (convergence)",
                   frozenset({"diversify", "converge"}): "mixed"}.get(frozenset(sig_dirs), "rejected (no change)")
    out = dict(verdict=verdict, reliable_ks=reliable, k_deepest_reliable=k2, detail=detail)
    out["verdict_text"] = p2a_text(out)
    return out


def p2a_text(v: dict) -> str:
    k2, code = v["k_deepest_reliable"], v["verdict"]
    if k2 is None:
        return "판정 불가: 신뢰할 수 있는 깊이가 없음"
    return {
        "supported": f"지지됨: 신뢰할 수 있는 가장 깊은 수순(k = {k2})에서 다양화 방향의 변화만 유의함",
        "rejected (convergence)": f"지지되지 않음, 반대 방향: k = {k2}에서 수렴 방향의 변화만 유의함",
        "mixed": f"근거가 엇갈림: k = {k2}에서 다양화와 수렴 방향의 변화가 함께 유의함",
        "rejected (no change)": f"지지되지 않음: 신뢰할 수 있는 가장 깊은 수순(k = {k2})에서 유의한 변화가 없음",
    }[code]


def h2_overall_text(p2: dict) -> str:
    """Sentence for the overall H2 verdict stored in p2.json (P2a + P2b)."""
    overall, pre = p2["verdict"], p2.get("verdict_pre_registered")
    notes = p2.get("verdict_notes", {})
    if overall == pre:
        return {"supported": "지지됨: 깊은 수순 구간에서 다양화 방향의 변화가 유의하고, 반대 증거가 없음",
                "rejected (convergence)": "지지되지 않음, 반대 방향: 깊은 수순 구간에서 수렴 방향의 변화만 유의함",
                "rejected (no change)": "지지되지 않음: 깊은 수순 구간에서 유의한 변화가 없음",
                "mixed": "근거가 엇갈림: 깊은 수순 구간에서 다양화와 수렴 방향의 변화가 함께 유의함"}.get(overall, overall)
    holm_p = min(notes.get("holm_deep_tests", {}).values(), default=float("nan"))
    aux = {"converge": "수렴", "diversify": "다양화"}
    dirs = "·".join(aux.get(d, d) for d in notes.get("auxiliary_directions_deep", []))
    pre_txt = {"supported": "지지됨", "rejected (convergence)": "수렴"}.get(pre, pre)
    s = f"근거가 엇갈림: 사전에 정한 규칙으로는 깊은 수순 구간의 작은 효과 때문에 \"{pre_txt}\"이지만"
    if not notes.get("holm_robust", True):
        s += f", 다중 비교(Holm) 보정 후에는 유의하지 않고(최소 p = {holm_p:.3f})"
    if notes.get("contradicted"):
        s += f", 같은 방식으로 검정한 보조 지표는 반대 방향({dirs})을 가리킴"
    return s


# ------------------------------------------------------------------ H3 (P3)
def h3_verdict(p_primary: float | None, sens_p: dict, sig_fa: list, sig_fb: list, n_fa: int = 12, n_fb: int = 4) -> dict:
    """Pre-registered rule + overall rule (added after seeing the result). p_primary None = energy not run."""
    fam = f"평균 위상 구조는 Betti 곡선 {len(sig_fb)}/{n_fb}개, 요약량 {len(sig_fa)}/{n_fa}개가 유의하게 바뀜"
    if p_primary is None:
        pre = None
        overall = "changed (family tests only)" if (sig_fa or sig_fb) else "no change (family tests only)"
    elif not sens_p:
        # robustness runs: the energy test is repeated without its own sigma / boundary sensitivity runs,
        # so the pre-registered rule (which needs them) cannot be applied in full
        pre = None
        prim = p_primary < 0.05
        overall = "primary significant" if prim else ("mixed" if (sig_fa or sig_fb) else "rejected")
        out = dict(verdict=overall, verdict_pre_registered=None, n_sig_F_A=len(sig_fa), n_sig_F_B=len(sig_fb),
                   p_primary=p_primary)
        out["verdict_text"] = (f"분포 전체 비교(에너지 검정)가 유의함(p = {p_primary:.3f}; 이 조건에서는 σ·경계 민감도 검정을 "
                               f"하지 않음). {fam}" if prim else
                               f"분포 전체 비교(에너지 검정)는 유의하지 않음(p = {p_primary:.3f}). {fam}")
        return out
    else:
        prim = p_primary < 0.05
        sens_ok = all(p < 0.05 for p in sens_p.values())
        pre = "supported" if (prim and sens_ok) else ("mixed" if prim else "rejected")
        sens_sig = [k for k, p in sens_p.items() if p < 0.05]
        overall = "mixed" if (pre == "rejected" and (sig_fa or sig_fb or sens_sig)) else pre
    out = dict(verdict=overall, verdict_pre_registered=pre, n_sig_F_A=len(sig_fa), n_sig_F_B=len(sig_fb),
               p_primary=p_primary)
    if p_primary is None:
        out["verdict_text"] = (f"분포 전체 비교(에너지 검정)는 이 조건에서 하지 않음. " +
                               (fam if (sig_fa or sig_fb) else "평균 위상 구조에서도 유의한 변화가 없음"))
    elif pre == "supported":
        out["verdict_text"] = "지지됨: 위상 구조 분포의 차이가 1차 검정과 모든 민감도 조건에서 유의함"
    elif pre == "mixed":
        out["verdict_text"] = "부분적으로 지지됨: 1차 검정은 유의하지만 일부 민감도 조건에서는 유의하지 않음"
    elif overall == "mixed":
        out["verdict_text"] = f"변화는 있지만 작음: 분포 전체를 비교하는 1차 검정은 유의하지 않지만, {fam}"
    else:
        out["verdict_text"] = "지지되지 않음: 1차 검정과 보조 검정 모두에서 유의한 변화가 없음"
    return out


# ------------------------------------------------------------------ H4 (P4)
def h4_model(cv: pd.DataFrame, model: str, ratio: float) -> dict:
    """Same as verdict_for in scripts/40_p4_classify.py."""
    A = cv[(cv.features == "F2+F3") & (cv.model == model)].pivot(index=["repeat", "fold"], columns="pos", values="auc")
    means = A.mean()
    n_best, n_min = int(means.idxmax()), int(means.idxmin())
    m, lo, hi, p = nb_interval(A[n_best].to_numpy() - 0.5, ratio)
    dm, dlo, dhi, dp = nb_interval(A[n_best].to_numpy() - A[n_min].to_numpy(), ratio)
    return dict(peak_move=n_best, min_move=n_min, auc_by_move={int(k): float(v) for k, v in means.items()},
                auc_peak=float(means[n_best]), auc_peak_ci=[0.5 + lo, 0.5 + hi], p_above_chance=p,
                peak_minus_min=dm, peak_minus_min_ci=[dlo, dhi], p_peak_vs_min=dp,
                above_chance=bool(lo > 0), peak_differs=bool(dlo > 0 or dhi < 0))


def h4_verdict(cv: pd.DataFrame, ratio: float, models=("LR", "RF")) -> dict:
    v = {m: h4_model(cv, m, ratio) for m in models}
    ok = [v[m]["above_chance"] and v[m]["peak_differs"] and v[m]["peak_minus_min"] > 0 for m in models]
    verdict = "supported" if all(ok) else ("mixed" if any(ok) else "rejected")
    out = dict(verdict=verdict, models=v)
    out["verdict_text"] = h4_text(out)
    return out


def h4_text(v: dict) -> str:
    ms = v["models"]
    peaks = {m: r["peak_move"] for m, r in ms.items()}
    aucs = ", ".join(f"{m} {r['auc_peak']:.3f}" for m, r in ms.items())
    where = (f"{next(iter(peaks.values()))}수째" if len(set(peaks.values())) == 1
             else " / ".join(f"{m} {p}수째" for m, p in peaks.items()))
    mins = {r["min_move"] for r in ms.values()}
    lowest = f"{mins.pop()}수째" if len(mins) == 1 else "가장 낮은 수순"
    if v["verdict"] == "supported":
        return f"지지됨: 시대 판별 정확도는 {where}에서 가장 높고(AUC {aucs}), {lowest}보다 유의하게 높음"
    if v["verdict"] == "mixed":
        good = [m for m, r in ms.items() if r["above_chance"] and r["peak_differs"] and r["peak_minus_min"] > 0]
        return f"한 모델({', '.join(good)})에서만 지지됨: 최고 정확도 위치 {where}(AUC {aucs})"
    return f"지지되지 않음: 수순에 따른 정확도 차이가 유의하지 않거나 우연 수준(AUC {aucs})"


# ------------------------------------------------------------------ robustness status of one tracked effect
def direction(sig: bool, delta: float) -> int:
    return int(np.sign(delta)) if sig else 0


def status(main_dir: int, cond_sig: bool, cond_delta: float, reliable: bool = True) -> str:
    """Plain-language status of a condition result relative to the main result."""
    if not reliable:
        return "이 조건에서는 신뢰할 수 없는 깊이"
    cdir = direction(cond_sig, cond_delta)
    word = "증가" if cond_delta > 0 else "감소"
    if main_dir == 0:
        return "결론 유지" if cdir == 0 else f"본 분석에서는 유의하지 않았으나 이 조건에서 유의({word})"
    if cdir == main_dir:
        return "결론 유지"
    if cdir == -main_dir:
        return "반대 방향으로 유의 — 결론이 뒤집힘"
    return "같은 방향이지만 유의하지 않음" if np.sign(cond_delta) == main_dir else "유의하지 않음(방향도 반대)"
