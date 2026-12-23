"""Download the CWI archive, survey SGF headers, count games per year.

Outputs
  data/raw/games.tgz, data/raw/MANIFEST.json
  results/tables/header_presence.csv   property presence rates over a hashed sample of SGFs
  results/tables/header_values.csv     most common values of BR/WR/EV/KM/HA/RU/SZ in that sample
  results/tables/archive_dirs.csv      SGF counts per top-level directory (with year range)
  results/tables/games_per_year.csv  games per DT year (raw archive, before any filtering)
  results/figures/fig_p0_games_per_year.{png,pdf}
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from goera import plotting
from goera.config import cli, write_json

UA = {"User-Agent": "goera-research-pipeline/0.1 (academic project)"}
PROP_RE = re.compile(rb"([A-Z]{1,2})\[((?:\\.|[^\]\\])*)\]")
YEAR_RE = re.compile(rb"DT\[\s*(\d{4})")
SURVEY_PROPS = ["DT", "KM", "HA", "RE", "PB", "PW", "BR", "WR", "RU", "EV", "GN", "SZ", "RO", "PC", "CA", "AB", "AW", "TM"]
VALUE_PROPS = ["BR", "WR", "KM", "HA", "RU", "SZ", "CA"]


def check_url(url: str) -> int | str:
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # network error
        return f"error: {e.__class__.__name__}"


def download(url: str, dest: Path) -> str:
    """Download with certificate verification. urllib first; if its CA bundle cannot verify the
    server chain (CWI omits an intermediate certificate), fall back to the system curl, which
    validates against the OS trust store. Verification is never disabled. Returns the method used."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if total:
                    print(f"\r  {got / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
        method = "urllib"
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLError):
            raise
        curl = shutil.which("curl.exe") or shutil.which("curl")
        if not curl:
            raise
        print(f"  urllib TLS verification failed ({e.reason}); using system curl (OS trust store)")
        subprocess.run([curl, "-sS", "--fail", "-L", "-A", UA["User-Agent"], "-o", str(tmp), url], check=True)
        method = "curl"
    tmp.replace(dest)
    return method


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def root_header(data: bytes) -> bytes:
    """Root node text: everything before the first move node."""
    m = re.search(rb";\s*[BW]\[", data[2:])
    return data[: m.start() + 2] if m else data[:2000]


def collection_of(path: str) -> str:
    parts = path.split("/")
    if parts and parts[0] == "games":
        parts = parts[1:]
    return parts[0] if len(parts) > 1 else "(root)"


def in_sample(path: str, frac: float, seed: int) -> bool:
    h = hashlib.sha1(f"{seed}|{path}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def make_figure(cfg, paths, per_year: pd.DataFrame, n_total: int) -> None:
    """fig_p0_games_per_year: raw SGF files per year (the caption in the report carries the title)."""
    plotting.setup()
    fig, ax = plotting.plt.subplots(figsize=(7.2, 3.0))
    py = per_year[(per_year.index >= 1950) & (per_year.index <= dt.date.today().year)]
    ax.bar(py.index, py.n_raw, width=0.8, color=plotting.BLUE, lw=0)
    eras = cfg["eras"]
    plotting.era_spans(ax, {"pre": eras["pre"], "transition": eras["transition"],
                            "post": [eras["post_start"], int(py.index.max())]})
    plotting.vline_2016(ax)
    ax.set_xlabel("Year (DT)")
    ax.set_ylabel("SGF files")
    plotting.add_n(ax, f"N = {int(py.n_raw.sum()):,} files with a DT year (of {n_total:,})")
    ax.grid(axis="x", visible=False)
    plotting.save(fig, "fig_p0_games_per_year", paths.figures)


def main() -> None:
    cfg, ns = cli(__doc__, [(("--fig-only",), dict(action="store_true",
                                                    help="redraw the figure from the saved survey tables"))])
    paths, dl = cfg.paths, cfg["download"]
    if ns.fig_only:  # games_per_year.csv is later overwritten by 02_clean, so re-count DT years in the archive
        years = []
        with tarfile.open(paths.raw / dl["filename"], "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".sgf")]
            for m in members:
                ym = YEAR_RE.search(tf.extractfile(m).read())
                years.append(int(ym.group(1)) if ym else -1)
        y = pd.Series(years)
        per_year = y[y > 0].value_counts().sort_index().rename("n_raw").to_frame()
        make_figure(cfg, paths, per_year, len(members))
        return
    archive = paths.raw / dl["filename"]
    manifest_path = paths.raw / "MANIFEST.json"

    status_a = check_url(dl["source_a_url"])
    print(f"Source A ({dl['source_a_url']}): HTTP {status_a}")

    method = None
    if not archive.exists() or cfg.force:
        print(f"Downloading {dl['url']} -> {archive}")
        method = download(dl["url"], archive)
    else:
        print(f"Archive present: {archive}")
    digest = sha256(archive)
    old = {}
    if manifest_path.exists():
        import json
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
    write_json({
        "url": dl["url"], "file": archive.name, "bytes": archive.stat().st_size, "sha256": digest,
        "downloaded": old.get("downloaded") if method is None else dt.datetime.now().isoformat(timespec="seconds"),
        "download_method": old.get("download_method") if method is None else method,
        "checked": dt.datetime.now().isoformat(timespec="seconds"),
        "source_a_url": dl["source_a_url"], "source_a_http_status": status_a,
    }, manifest_path)
    print(f"sha256 {digest}")

    # The archive survey describes the whole archive: run it once, on full runs only.
    if cfg.sample is not None:
        print("[skip] archive survey runs on full (non --sample) runs only")
        return
    if (paths.tables / "header_presence.csv").exists() and not cfg.force:
        print("[skip] archive survey outputs exist (use --force to redo)")
        return

    # ---- single pass over the archive -------------------------------------------------------
    n_print, n_survey = dl["n_header_print"], dl["n_header_survey"]
    with tarfile.open(archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".sgf")]
        n_total = len(members)
        frac = min(1.0, n_survey / max(n_total, 1))
        print(f"SGF members: {n_total:,}")

        year_rows, presence, values = [], collections.Counter(), collections.defaultdict(collections.Counter)
        n_surveyed, printed = 0, 0
        for m in members:
            data = tf.extractfile(m).read()
            coll = collection_of(m.name)
            ym = YEAR_RE.search(data)
            year_rows.append((m.name, coll, int(ym.group(1)) if ym else -1, data.count(b";B[") + data.count(b";W[")))
            if in_sample(m.name, frac, cfg.seed):
                n_surveyed += 1
                head = root_header(data)
                props = {k.decode(): v for k, v in PROP_RE.findall(head)}
                for p in SURVEY_PROPS:
                    presence[p] += p in props
                for p in VALUE_PROPS:
                    if p in props:
                        values[p][props[p].decode("latin-1").strip()] += 1
                if b"EV[" in head:
                    ev = props.get("EV", b"").decode("latin-1")
                    values["EV_root"][re.sub(r"\d+(st|nd|rd|th)?\s*", "", ev).strip()[:60]] += 1
                if printed < n_print:
                    printed += 1
                    print(f"\n--- [{printed}] {m.name}\n{head.decode('latin-1').strip()[:600]}")

    df = pd.DataFrame(year_rows, columns=["path", "collection", "year", "n_moves_approx"])

    # ---- tables -----------------------------------------------------------------------------
    pres = pd.DataFrame({"property": SURVEY_PROPS,
                         "present": [presence[p] for p in SURVEY_PROPS]})
    pres["n_surveyed"] = n_surveyed
    pres["rate"] = pres["present"] / max(n_surveyed, 1)
    pres.to_csv(paths.tables / "header_presence.csv", index=False)

    vrows = [(p, v, c) for p, cnt in values.items() for v, c in cnt.most_common(40)]
    pd.DataFrame(vrows, columns=["property", "value", "count"]).to_csv(paths.tables / "header_values.csv", index=False)

    dirs = (df.assign(valid=df.year > 0)
              .groupby("collection")
              .agg(n=("path", "size"), year_min=("year", lambda s: s[s > 0].min() if (s > 0).any() else np.nan),
                   year_max=("year", "max"), n_no_year=("valid", lambda s: int((~s).sum())))
              .sort_values("n", ascending=False))
    dirs.to_csv(paths.tables / "archive_dirs.csv")

    per_year = df[df.year > 0].groupby("year").size().rename("n_raw").to_frame()
    per_year.to_csv(paths.tables / "games_per_year.csv")

    make_figure(cfg, paths, per_year, n_total)

    # ---- console summary --------------------------------------------------------------------
    print("\n=== header presence (sample of", n_surveyed, ")")
    print(pres[["property", "rate"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== top-level directories")
    print(dirs.head(60).to_string())
    print("\n=== games per year 1990-2026 (raw)")
    print(per_year.loc[1990:2026].T.to_string())
    print(f"\nfiles without a DT year: {(df.year < 0).sum():,}")


if __name__ == "__main__":
    sys.exit(main())
