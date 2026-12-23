"""Collect the main results of P1-P4 in results/summary.json.

Per hypothesis: verdict (machine code), verdict_text (the verdict as a sentence),
verdict_pre_registered where the overall verdict differs, a few key numbers, and a robustness summary.

Reads results/p1-p4.json, data_summary.json, robustness.json (run 10-60 first).
"""
from __future__ import annotations

import json
import sys

from goera.config import cli, write_json
from goera.verdicts import h1_text, h2_overall_text, h3_verdict, p2a_text


def load(P, name):
    return json.loads((P.results / f"{name}.json").read_text(encoding="utf-8"))


def robustness_summary(rob: dict) -> dict:
    by_h = {}
    for v in rob["verdicts"]:
        h = v["hypothesis"].split(" ")[0]
        d = by_h.setdefault(h, {"conditions": 0, "same_verdict": 0, "changed": []})
        if v["condition"] == "baseline":
            continue
        d["conditions"] += 1
        if v["verdict_changed"]:
            d["changed"].append({"condition": v["condition"], "label": v["condition_label"],
                                 "verdict_text": v["verdict_text"]})
        else:
            d["same_verdict"] += 1
    return by_h


def main() -> None:
    cfg, _ = cli(__doc__)
    P = cfg.paths
    ds, p1, p2, p3, p4, rob = (load(P, n) for n in ("data_summary", "p1", "p2", "p3", "p4", "robustness"))
    eras = cfg["eras"]
    T = p1["T"]

    h1 = {"verdict": p1["verdict"], "verdict_text": h1_text(p1), "k_star": p1["k_star"],
          "delta_H_by_k": p1["delta_H_by_k"], "ci95": p1["ci95"], "p_perm": p1["p_perm"],
          "k_decrease": p1["k_decrease"], "k_increase": p1["k_increase"],
          "signatures": p1.get("signatures", {})}
    k2 = p2["k_deepest_reliable"]
    h2 = {"verdict": p2["verdict"], "verdict_text": h2_overall_text(p2),
          "verdict_pre_registered": p2.get("verdict_pre_registered"),
          "alpha": p2["alpha"], "beta": p2["beta"], "k_for_alpha_beta": k2,
          "P2a_verdict_text": p2a_text({"verdict": p2["verdict_P2a"], "k_deepest_reliable": k2}),
          "P2b_window_verdicts": p2.get("P2b", {}).get("window_verdicts", {}),
          "notes": p2.get("verdict_notes", {})}
    v3 = h3_verdict(p3["p_value"], {k: v["p_year"] for k, v in p3["sensitivity"].items()},
                    p3["F_A_significant_holm"], p3["F_B_significant_holm"])
    h3 = {"verdict": p3["verdict"], "verdict_text": v3["verdict_text"],
          "verdict_pre_registered": p3.get("verdict_pre_registered"),
          "energy_stat": p3["energy_stat"], "p_value": p3["p_value"], "n": p3["n"], "sigma": p3["sigma"],
          "sensitivity": p3["sensitivity"], "F_A_significant_holm": p3["F_A_significant_holm"],
          "F_B_significant_holm": p3["F_B_significant_holm"]}
    from goera.verdicts import h4_text
    h4 = {"verdict": p4["verdict"], "verdict_text": h4_text({"verdict": p4["verdict"], "models": p4["models"]}),
          "auc_by_move": p4["auc_by_move"], "peak_move": p4["peak_move"], "auc_by_move_model": "RF",
          "models": {m: {k: v[k] for k in ("peak_move", "auc_peak", "auc_peak_ci", "auc_by_move", "peak_minus_min",
                                           "peak_minus_min_ci")} for m, v in p4["models"].items()},
          "F1_opening_prefix_auc": p4["F1"]["auc"], "F1_single_k_auc": p4["F1"]["single_k_auc"]}
    by_h = robustness_summary(rob)
    notes = []
    for h, d in by_h.items():
        s = f"{h}: {d['conditions']}개 조건 중 {d['same_verdict']}개에서 판정이 같음"
        if d["changed"]:
            s += " (바뀐 조건: " + ", ".join(c["label"] for c in d["changed"]) + ")"
        notes.append(s)
    notes.append("반대 방향으로 유의해진 효과: " + (f"{len(rob['flips'])}개" if rob["flips"] else "없음"))
    summary = {
        "data": {"source": cfg["source"], "description": "CWI collection (predominantly Japanese)",
                 "n_games_after_filter": ds["n_clean"], "n_games_parsed": ds["n_parsed"],
                 "years": [eras["pre"][0], T], "years_long_term_context": [eras["long_term"][0], T],
                 "eras": {"pre": eras["pre"], "transition_excluded": eras["transition"], "post": [eras["post_start"], T]},
                 "n_per_year": ds["n_per_year"]},
        "H1": h1, "H2": h2, "H3": h3, "H4": h4,
        "robustness": {"sign_stable": len(rob["flips"]) == 0, "notes": "; ".join(notes), "by_hypothesis": by_h},
    }
    write_json(summary, P.results / "summary.json")
    for h in ("H1", "H2", "H3", "H4"):
        print(f"{h}: {summary[h]['verdict_text']}")
    print("robustness:", summary["robustness"]["notes"])


if __name__ == "__main__":
    sys.exit(main())
