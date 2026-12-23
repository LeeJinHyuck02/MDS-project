"""Game filters that select official even games between professionals on a 19x19 board.

Every step is logged as (step, rule, n_before, n_removed, n_after) in filter_log.csv.
"""
from __future__ import annotations

import hashlib
import re
from typing import Callable

import numpy as np
import pandas as pd


def _norm_name(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"[^0-9a-z぀-ヿ㐀-鿿가-힯]", "", str(s).lower())


def moves_hash(moves, n: int | None = None) -> str:
    a = np.asarray(moves, dtype=np.int16)
    if n is not None:
        a = a[:n]
    return hashlib.blake2b(a.tobytes(), digest_size=8).hexdigest()


def ai_regex(names: list[str]) -> re.Pattern:
    parts = []
    for nm in names:
        if nm.isascii():
            parts.append(r"(?<![A-Za-z])" + re.escape(nm) + r"(?![A-Za-z])")
        else:
            parts.append(re.escape(nm))
    return re.compile("|".join(parts), flags=re.IGNORECASE)


def ai_mask(df: pd.DataFrame, names: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    rx = ai_regex(names)

    def match(s):
        if s is None or (isinstance(s, float) and np.isnan(s)):
            return None
        m = rx.search(str(s))
        return m.group(0) if m else None

    mb = df["black"].map(match)
    mw = df["white"].map(match)
    mask = mb.notna() | mw.notna()
    matches = df.loc[mask, ["game_id", "path", "year", "event", "black", "white"]].copy()
    matches["matched"] = (mb[mask].fillna("") + " | " + mw[mask].fillna("")).str.strip(" |")
    return mask, matches


def annotate(df: pd.DataFrame, fcfg: dict) -> pd.DataFrame:
    """Add flag columns used by filters and robustness checks (no rows removed)."""
    df = df.copy()
    intl, players = set(fcfg["international_dirs"]), set(fcfg["player_dirs"])
    df["is_international"] = df["collection"].isin(intl)
    df["is_player_dir"] = df["collection"].isin(players)
    ama = re.compile(fcfg["amateur_rank_pattern"])
    pro = re.compile(fcfg["pro_rank_pattern"])
    pair_r = re.compile(fcfg["pair_rank_pattern"])

    def has(rx, s):
        return s is not None and not (isinstance(s, float) and np.isnan(s)) and bool(rx.search(str(s)))

    df["amateur"] = [has(ama, b) or has(ama, w) for b, w in zip(df["black_rank"], df["white_rank"])]
    df["rank_pro_confirmed"] = [has(pro, b) and has(pro, w) and not (has(ama, b) or has(ama, w))
                                for b, w in zip(df["black_rank"], df["white_rank"])]
    pair_ev = df["event"].fillna("").str.contains(fcfg["pair_go_pattern"], regex=True)
    pair_rk = [has(pair_r, b) or has(pair_r, w) for b, w in zip(df["black_rank"], df["white_rank"])]
    df["pair_go"] = pair_ev.to_numpy() | np.asarray(pair_rk, dtype=bool)
    return df


class FilterLog:
    def __init__(self, n0: int):
        self.rows = [("0", "parsed games", n0, 0, n0)]

    def apply(self, df: pd.DataFrame, step: str, rule: str, drop: pd.Series | np.ndarray) -> pd.DataFrame:
        drop = np.asarray(drop, dtype=bool)
        out = df.loc[~drop]
        self.rows.append((step, rule, len(df), int(drop.sum()), len(out)))
        return out

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["step", "rule", "n_before", "n_removed", "n_after"])


def apply_filters(df: pd.DataFrame, cfg) -> tuple[pd.DataFrame, FilterLog, pd.DataFrame]:
    """Steps 1-6b. Step 7 (replay legality) is applied by the caller after replay."""
    f = cfg["filters"]
    log = FilterLog(len(df))
    df = annotate(df, f)

    df = log.apply(df, "1", f"board size != {f['board_size']}", df["size"] != f["board_size"])
    df = log.apply(df, "2", "handicap (HA > 0 or AB/AW setup stones)", (df["handicap"] > 0) | df["has_setup"])
    df = log.apply(df, "2b", "excluded directories: " + ",".join(f["excluded_dirs"]),
                   df["collection"].isin(f["excluded_dirs"]))
    df = log.apply(df, "2c", "pair go (EV mentions pair, or '&' in a rank field)", df["pair_go"])
    df = log.apply(df, "2d", "amateur involved (ama / insei / kyu in BR or WR)", df["amateur"])
    df = log.apply(df, "3", "date (DT year) missing or unparseable", df["year"].isna())
    df = log.apply(df, "4", f"fewer than {f['min_moves']} moves", df["n_moves"] < f["min_moves"])
    mask, ai_matches = ai_mask(df, f["ai_names"])
    df = log.apply(df, "5", "AI player (name list in config)", mask)

    # 6: (date, black, white, first-50-moves hash); prefer tournament-directory copies
    df = df.assign(
        _date_key=df["date"].fillna(df["year"].astype("Int64").astype(str)),
        _b=df["black"].map(_norm_name), _w=df["white"].map(_norm_name),
        _h50=df["moves"].map(lambda m: moves_hash(m, 50)),
        _hall=df["moves"].map(moves_hash),
    ).sort_values(["is_player_dir", "path"])
    dup6 = df.duplicated(["_date_key", "_b", "_w", "_h50"], keep="first")
    df = log.apply(df, "6", "duplicate (date, black, white, first-50-moves hash)", dup6)
    dup6b = df.duplicated(["year", "_hall"], keep="first")
    df = log.apply(df, "6b", "duplicate (year, full move-sequence hash)", dup6b)
    df = df.drop(columns=["_date_key", "_b", "_w", "_h50"]).rename(columns={"_hall": "moves_hash"})
    df = df.sort_values("path").reset_index(drop=True)
    df["year"] = df["year"].astype(int)
    return df, log, ai_matches


def sequence_invalid(df: pd.DataFrame) -> pd.Series:
    """Step 7a: first move not by Black, or colours do not alternate."""
    return (df["first_colour"] != "b") | df["non_alternating"]


Predicate = Callable[[pd.DataFrame], pd.Series]
