"""Process pools that are safe on Windows.

Spawned workers import numpy afresh. Without a limit, each worker starts one OpenBLAS thread per
core, and 15 workers x 16 threads exhausted OpenBLAS buffer memory ("Memory allocation still failed
after 10 retries"), which hung the pool. Workers therefore run single-threaded BLAS; parallelism
comes from the processes.
"""
from __future__ import annotations

import os
from multiprocessing import Pool

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def make_pool(n_workers: int, initializer=None, initargs=()) -> Pool:
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    for k in THREAD_VARS:
        os.environ[k] = "1"  # inherited by the spawned children at creation time
    try:
        return Pool(n_workers, initializer=initializer, initargs=initargs)
    finally:
        for k, v in saved.items():  # the parent keeps its own settings
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
