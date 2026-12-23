"""Parse every SGF in the archive (main line only) into interim/games_raw.parquet.

Outputs
  <interim>/games_raw.parquet
  <tables>/parse_errors.csv
"""
from __future__ import annotations

import sys
import time

from goera.config import cli
from goera.io_sgf import parse_archive, to_parquet


def main() -> None:
    cfg, _ = cli(__doc__)
    archive = cfg.paths.raw / cfg["download"]["filename"]
    out = cfg.paths.interim / "games_raw.parquet"
    if out.exists() and not cfg.force:
        print(f"[skip] {out} exists (use --force to rebuild)")
        return
    t0 = time.time()
    df, errors = parse_archive(archive, cfg.workers, cfg.sample, cfg.seed)
    to_parquet(df, out)
    errors.to_csv(cfg.paths.tables / "parse_errors.csv", index=False)
    print(f"parsed {len(df):,} games, {len(errors):,} parse errors in {time.time() - t0:.0f}s -> {out}")
    if len(errors):
        print(errors["error"].str.split(":").str[0].value_counts().head(10).to_string())


if __name__ == "__main__":
    sys.exit(main())
