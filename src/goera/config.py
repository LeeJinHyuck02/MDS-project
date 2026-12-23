"""Configuration loading, path management and reproducible RNG streams."""
from __future__ import annotations

import argparse
import json
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Paths:
    root: Path
    raw: Path
    interim: Path
    processed: Path
    results: Path

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def tables(self) -> Path:
        return self.results / "tables"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.interim, self.processed, self.figures, self.tables):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class Config:
    raw: dict[str, Any]
    paths: Paths
    sample: float | None
    force: bool = False

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def workers(self) -> int:
        w = self.raw.get("workers", "auto")
        if w == "auto":
            return max(1, (os.cpu_count() or 2) - 1)
        return int(w)

    @property
    def tag(self) -> str:
        return "full" if self.sample is None else f"s{self.sample:g}"


def sample_tag(sample: float | None) -> str:
    return "full" if sample is None else f"s{sample:g}"


def load_config(path: str | Path | None = None, sample: float | None = None, force: bool = False) -> Config:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    p = raw["paths"]
    if sample is None:
        paths = Paths(
            root=ROOT,
            raw=ROOT / p["raw"],
            interim=ROOT / p["interim"],
            processed=ROOT / p["processed"],
            results=ROOT / p["results"],
        )
    else:
        tag = sample_tag(sample)
        base = ROOT / p["sample_data"] / tag
        paths = Paths(
            root=ROOT,
            raw=ROOT / p["raw"],  # the raw archive is shared between sample and full runs
            interim=base / "interim",
            processed=base / "processed",
            results=ROOT / p["sample_results"] / tag,
        )
    return Config(raw=raw, paths=paths.ensure(), sample=sample, force=force)


def cli(description: str, extra: list[tuple[tuple, dict]] | None = None) -> tuple[Config, argparse.Namespace]:
    """Common argument parser for scripts: --sample, --force, --config."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--sample", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--config", default=None)
    for args, kwargs in extra or []:
        ap.add_argument(*args, **kwargs)
    ns = ap.parse_args()
    cfg = load_config(ns.config, sample=ns.sample, force=ns.force)
    return cfg, ns


def rng_for(seed: int, *tags: Any) -> np.random.Generator:
    """Independent, reproducible stream per (seed, tags). Never uses Python's salted hash()."""
    key = zlib.crc32("|".join(map(str, tags)).encode("utf-8"))
    return np.random.default_rng(np.random.SeedSequence([int(seed), key]))


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
