"""SGF parsing straight from the tar archive (main line only, via sgfmill).

Coordinates: idx = 19*r + c with r = SGF row letter (top = 0); sgfmill uses (row, col) with
row 0 at the bottom, so r = 18 - row. Pass = 361.
"""
from __future__ import annotations

import hashlib
import re
import tarfile
from .parallel import make_pool
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa

from .symmetry import PAD, PASS, SIZE

DATE_RE = re.compile(r"^\s*(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")


def game_id_of(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


def collection_of(path: str) -> str:
    parts = path.split("/")
    if parts and parts[0] == "games":
        parts = parts[1:]
    return parts[0] if len(parts) > 1 else "(root)"


def in_sample(path: str, frac: float | None, seed: int) -> bool:
    if frac is None or frac >= 1:
        return True
    h = hashlib.sha1(f"{seed}|{path}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def iter_archive(tgz: Path, sample_frac: float | None = None, seed: int = 0) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith(".sgf"):
                continue
            if not in_sample(m.name, sample_frac, seed):
                continue
            f = tf.extractfile(m)
            if f is not None:
                yield m.name, f.read()


def parse_date(dt: str | None) -> tuple[str | None, int | None, str | None]:
    """First date only. Returns (iso date or None, year or None, precision in {day, month, year})."""
    if not dt:
        return None, None, None
    m = DATE_RE.match(dt)
    if not m:
        return None, None, None
    y = int(m.group(1))
    if not 1600 <= y <= 2100:
        return None, None, None
    mo, d = m.group(2), m.group(3)
    if mo and d:
        try:
            iso = pd.Timestamp(year=y, month=int(mo), day=int(d)).date().isoformat()
            return iso, y, "day"
        except ValueError:
            return None, y, "year"
    if mo:
        return None, y, "month"
    return None, y, "year"


def _prop(root, name: str):
    try:
        return root.get(name) if root.has_property(name) else None
    except Exception:
        return None


def _raw_prop(root, name: str) -> str | None:
    try:
        if not root.has_property(name):
            return None
        return root.get_raw(name).decode("utf-8", errors="replace")
    except Exception:
        return None


def _to_float(x) -> float | None:
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return None


def _to_int(x) -> int | None:
    try:
        return int(float(str(x).strip()))
    except (TypeError, ValueError):
        return None


def parse_sgf(path: str, data: bytes) -> dict:
    """One row of games_raw. On failure returns {'path', 'error'}."""
    from sgfmill import sgf

    try:
        try:
            game = sgf.Sgf_game.from_bytes(data, override_encoding="utf-8")
        except (ValueError, UnicodeDecodeError):
            game = sgf.Sgf_game.from_bytes(data)
    except Exception as e:
        return {"path": path, "error": f"{e.__class__.__name__}: {e}"[:200]}

    try:
        size = game.get_size()
        root = game.get_root()
        dt_raw = _raw_prop(root, "DT")
        date, year, precision = parse_date(dt_raw)
        moves: list[int] = []
        colours: list[str] = []
        for node in game.get_main_sequence()[1:]:
            colour, move = node.get_move()
            if colour is None:
                continue
            colours.append(colour)
            if move is None:
                moves.append(PASS)
            else:
                row, col = move
                moves.append((size - 1 - row) * size + col)
        non_alt = any(colours[i] == colours[i - 1] for i in range(1, len(colours)))
        return {
            "game_id": game_id_of(path),
            "path": path,
            "collection": collection_of(path),
            "size": size,
            "dt_raw": dt_raw,
            "date": date,
            "year": year,
            "date_precision": precision,
            "black": _prop(root, "PB"),
            "white": _prop(root, "PW"),
            "black_rank": _prop(root, "BR"),
            "white_rank": _prop(root, "WR"),
            "event": _prop(root, "EV") or _prop(root, "GN"),
            "round": _prop(root, "RO"),
            "place": _prop(root, "PC"),
            "komi": _to_float(_raw_prop(root, "KM")),
            "handicap": _to_int(_raw_prop(root, "HA")) or 0,
            "rules": _prop(root, "RU"),
            "result": _prop(root, "RE"),
            "has_setup": bool(root.has_property("AB") or root.has_property("AW")),
            "first_colour": colours[0] if colours else None,
            "non_alternating": bool(non_alt),
            "moves": moves,
            "n_moves": len(moves),
            "error": None,
        }
    except Exception as e:
        return {"path": path, "error": f"{e.__class__.__name__}: {e}"[:200]}


def _parse_chunk(chunk: list[tuple[str, bytes]]) -> list[dict]:
    return [parse_sgf(p, d) for p, d in chunk]


def _chunks(it: Iterator, n: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def parse_archive(tgz: Path, n_workers: int, sample_frac: float | None, seed: int,
                  chunk: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    it = _chunks(iter_archive(tgz, sample_frac, seed), chunk)
    if n_workers <= 1:
        for ch in it:
            rows.extend(_parse_chunk(ch))
    else:
        with make_pool(n_workers) as pool:
            for res in pool.imap_unordered(_parse_chunk, it):
                rows.extend(res)
                print(f"\r  parsed {len(rows):,}", end="", flush=True)
        print()
    errors = pd.DataFrame([r for r in rows if r.get("error")], columns=["path", "error"])
    ok = [r for r in rows if not r.get("error")]
    df = pd.DataFrame(ok)
    if len(df):
        df = df.drop(columns=["error"]).sort_values("path").reset_index(drop=True)
    return df, errors


def to_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write with moves as list<int16>."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    if "moves" in df.columns:
        idx = table.schema.get_field_index("moves")
        table = table.set_column(idx, "moves", pa.array(df["moves"].tolist(), type=pa.list_(pa.int16())))
    path.parent.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq

    pq.write_table(table, path)


def moves_matrix(moves, K: int, pad: int = PAD) -> np.ndarray:
    """(G, K) int16 matrix of the first K moves (pad past the end). Accepts a pandas Series of lists."""
    G = len(moves)
    M = np.full((G, K), pad, dtype=np.int16)
    for i, mv in enumerate(moves):
        mv = np.asarray(mv, dtype=np.int16)[:K]
        M[i, : len(mv)] = mv
    return M


__all__ = ["parse_date", "parse_sgf", "parse_archive", "iter_archive", "moves_matrix", "to_parquet",
           "game_id_of", "collection_of", "in_sample", "SIZE"]
