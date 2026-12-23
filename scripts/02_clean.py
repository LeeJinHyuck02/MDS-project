"""Filter, replay (legality + snapshots + 3x3 patterns), canonical prefixes.

Outputs
  <processed>/games.parquet      cleaned games (metadata, moves, flags)
  <processed>/prefixes.parquet   game_id, year, c01..c20 (canonical moves), p01..p20 (prefix IDs)
  <processed>/boards.parquet     game_id, n, board (361 int8 bytes), caps_b, caps_w   (years >= store_from_year)
  <processed>/patterns.parquet   game_id, pats (list<int16>, 3x3 pattern ID before moves 1..250, -1 = pass)
  <tables>/filter_log.csv, games_per_year.csv, replay_illegal.csv, ai_matches.csv
  <results>/data_summary.json
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from goera.config import cli, write_json
from goera.filters import apply_filters, sequence_invalid
from goera.io_sgf import moves_matrix, to_parquet
from goera.replay import replay_all
from goera.sample import choose_n_per_year, last_complete_year
from goera.symmetry import canonical_prefixes, prefix_ids

SPEC_COLS = ["game_id", "source", "date", "year", "black", "white", "black_rank", "white_rank", "event",
             "country", "komi", "handicap", "rules", "result", "has_setup", "moves", "n_moves"]
EXTRA_COLS = ["path", "collection", "round", "date_precision", "is_international", "is_player_dir",
              "rank_pro_confirmed", "moves_hash"]


def main() -> None:
    cfg, _ = cli(__doc__)
    P = cfg.paths
    out_games = P.processed / "games.parquet"
    if out_games.exists() and not cfg.force:
        print(f"[skip] {out_games} exists (use --force to rebuild)")
        return
    t0 = time.time()
    raw = pd.read_parquet(P.interim / "games_raw.parquet")
    print(f"loaded {len(raw):,} parsed games")

    df, log, ai_matches = apply_filters(raw, cfg)
    df = log.apply(df, "7a", "first move not Black, or colours do not alternate", sequence_invalid(df))

    # ---- replay every remaining game (legality for all years; snapshots/patterns from store_from_year)
    rc = cfg["replay"]
    store = (df["year"] >= rc["store_from_year"]).to_numpy()
    items = [(gid, m.tolist(), bool(s)) for gid, m, s in zip(df["game_id"], df["moves"], store)]
    t1 = time.time()
    res = replay_all(items, rc["snap_at"], rc["pat_upto"], cfg.workers)
    print(f"replay: {len(items):,} games in {time.time() - t1:.0f}s")
    res_by_id = {r[0]: r for r in res}
    illegal = pd.DataFrame([(r[0], r[1], r[2]) for r in res if r[1] is not None],
                           columns=["game_id", "illegal", "illegal_at"])
    illegal = illegal.merge(df[["game_id", "path", "year", "n_moves"]], on="game_id", how="left")
    illegal.to_csv(P.tables / "replay_illegal.csv", index=False)
    df = log.apply(df, "7b", "illegal move in replay (occupied / ko / suicide)", df["game_id"].isin(illegal["game_id"]))
    df = df.reset_index(drop=True)

    # ---- games.parquet
    df["source"] = cfg["source"]
    df["country"] = "NA"
    to_parquet(df[SPEC_COLS + EXTRA_COLS], out_games)

    # ---- prefixes.parquet
    K = cfg["p1"]["k_max"]
    M = moves_matrix(df["moves"], K)
    C = canonical_prefixes(M)
    ids = prefix_ids(C)
    pref = pd.DataFrame({"game_id": df["game_id"], "year": df["year"].astype(np.int16)})
    for k in range(K):
        pref[f"c{k + 1:02d}"] = C[:, k]
    for k in range(K):
        pref[f"p{k + 1:02d}"] = ids[:, k]
    pref.to_parquet(P.processed / "prefixes.parquet", index=False)

    # ---- boards.parquet / patterns.parquet (kept games only)
    keep = set(df["game_id"])
    b_rows = [(gid, n, blob, cb, cw)
              for gid, ill, _, snaps, _ in res if gid in keep
              for n, (blob, (cb, cw)) in snaps.items()]
    boards = pa.table({
        "game_id": pa.array([r[0] for r in b_rows], pa.string()),
        "n": pa.array([r[1] for r in b_rows], pa.int16()),
        "board": pa.array([r[2] for r in b_rows], pa.binary(361)),
        "caps_b": pa.array([r[3] for r in b_rows], pa.int16()),
        "caps_w": pa.array([r[4] for r in b_rows], pa.int16()),
    })
    pq.write_table(boards, P.processed / "boards.parquet")
    p_rows = [(gid, np.frombuffer(pats, dtype=np.int16).tolist())
              for gid, ill, _, _, pats in res if gid in keep and pats is not None]
    pq.write_table(pa.table({
        "game_id": pa.array([r[0] for r in p_rows], pa.string()),
        "pats": pa.array([r[1] for r in p_rows], pa.list_(pa.int16())),
    }), P.processed / "patterns.parquet")

    # ---- tables
    flog = log.frame()
    flog.to_csv(P.tables / "filter_log.csv", index=False)
    ai_matches.to_csv(P.tables / "ai_matches.csv", index=False)
    yr = lambda d: d.groupby("year").size()  # noqa: E731
    gpy = pd.DataFrame({
        "n_parsed": raw.dropna(subset=["year"]).astype({"year": int}).groupby("year").size(),
        "n_clean": yr(df),
        "n_clean_domestic": yr(df[~df["is_international"]]),
        "n_clean_pro_confirmed": yr(df[df["rank_pro_confirmed"]]),
        "n_clean_player_dirs": yr(df[df["is_player_dir"]]),
        "n_clean_ge150_moves": yr(df[df["n_moves"] >= cfg["p4"]["min_moves"]]),
    }).fillna(0).astype(int)
    gpy.index.name = "year"
    gpy.to_csv(P.tables / "games_per_year.csv")

    # ---- checkpoint numbers
    eras = cfg["eras"]
    counts = gpy["n_clean"]
    T = last_complete_year(counts, eras["post_start"], cfg["sampling"]["complete_year_frac"], eras["post_end"])
    years = list(range(eras["pre"][0], T + 1))
    N_year, y_min = choose_n_per_year(counts, years, cfg["sampling"]["n_cap"], cfg["sampling"]["n_frac"])
    dup = flog[flog.step.isin(["6", "6b"])]
    before_dup = int(flog.loc[flog.step == "6", "n_before"].iloc[0])
    n_replayed = len(items)
    summary = {
        "sample": cfg.sample,
        "n_parsed": len(raw),
        "n_clean": len(df),
        "n_boards_games": int(boards.num_rows // max(len(rc["snap_at"]), 1)),
        "T_last_complete_year": T,
        "n_per_year": N_year,
        "n_per_year_bottleneck_year": y_min,
        "min_clean_count_2010_T": int(counts.reindex(years).min()),
        "duplicates_removed": int(dup["n_removed"].sum()),
        "duplicate_rate": float(dup["n_removed"].sum() / max(before_dup, 1)),
        "illegal_removed": len(illegal),
        "illegal_rate": float(len(illegal) / max(n_replayed, 1)),
        "illegal_kinds": illegal["illegal"].value_counts().to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(summary, P.results / "data_summary.json")

    print("\n=== filter log")
    print(flog.to_string(index=False))
    print("\n=== games per year (clean), 2008-2026")
    print(gpy.loc[2008:2026].T.to_string())
    print("\n=== summary")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nAI matches written for review: {len(ai_matches)} games")
    if len(ai_matches):
        print(ai_matches["matched"].value_counts().head(15).to_string())


if __name__ == "__main__":
    sys.exit(main())
