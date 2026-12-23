"""Task runner (replaces the Makefile on Windows).

Usage:
    python tasks.py <task> [--sample 0.01] [--force]

Tasks: download, data, p1, p2, p3, p4, robust, posthoc, summary, test, all
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not VENV_PY.exists():
    VENV_PY = ROOT / ".venv" / "bin" / "python"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable

TASKS: dict[str, list[str]] = {
    "download": ["00_download.py"],
    "data": ["00_download.py", "01_parse.py", "02_clean.py"],
    "p1": ["10_p1_entropy.py"],
    "p2": ["20_p2_powerlaw.py", "21_p2b_patterns.py"],
    "p3": ["30_p3_tda.py"],
    "p4": ["40_p4_classify.py"],
    "robust": ["60_robustness.py"],
    "posthoc": ["11_p1_checks.py", "12_p1_placebo.py", "31_p3_by_move.py", "45_p4_placebo.py", "91_depth_profile.py"],
    "summary": ["90_summary.py"],
}
TASKS["all"] = [s for t in ("data", "p1", "p2", "p3", "p4", "robust", "posthoc", "summary") for s in TASKS[t]]


def run(cmd: list[str]) -> None:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted([*TASKS, "test"]))
    ap.add_argument("--sample", type=float, default=None, help="fraction of games, e.g. 0.01")
    ap.add_argument("--force", action="store_true", help="recompute cached outputs")
    args, extra = ap.parse_known_args()

    if args.task == "test":
        run([PY, "-m", "pytest", "-q", *extra])
        return
    passthrough = []
    if args.sample is not None:
        passthrough += ["--sample", str(args.sample)]
    if args.force:
        passthrough.append("--force")
    for script in TASKS[args.task]:
        run([PY, str(ROOT / "scripts" / script), *passthrough, *extra])


if __name__ == "__main__":
    main()
