"""Sequential matrix multiplication baselines (CS-424 course project).

This file provides the two reference implementations that the MPI version is
compared against:

1. ``naive_matmul``   - the classic triple loop ``C[i][j] += A[i][k] * B[k][j]``
   written with plain Python scalars.  It is O(n^3) with a huge constant, so it
   is only used for small matrices (n <= 200) to show *why* a better algorithm
   and parallelism are needed.
2. ``numpy_matmul``   - the single-threaded NumPy baseline (``A @ B``), which is
   the fair "best sequential program" used to compute speedup.

Run examples
------------
    python sequential.py --size 500 --repeats 3
    python sequential.py --size 150 --repeats 1 --naive

The program prints a human readable line plus one machine readable line::

    RESULT {"size": 500, "method": "numpy", "time": 0.0612, ...}

``benchmark.py`` parses the ``RESULT`` line with ``json.loads``.
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

# A naive triple loop needs ~n^3 Python operations; 200 is already slow.
NAIVE_MAX_SIZE = 200


def naive_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference O(n^3) triple-loop multiplication using Python scalars.

    Kept deliberately unoptimised: this is the textbook algorithm students must
    be able to explain, and its slowness motivates parallelisation.

    Parameters
    ----------
    a, b : np.ndarray
        Square float64 matrices of the same shape (n, n).

    Returns
    -------
    np.ndarray
        The product ``a @ b``.
    """
    n = a.shape[0]
    c = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            total = 0.0
            for k in range(n):
                total += a[i, k] * b[k, j]
            c[i, j] = total
    return c


def numpy_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sequential baseline using NumPy's optimised BLAS-backed matmul."""
    return a @ b


def make_matrices(size: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create the same fixed-seed float64 matrices that the MPI version uses."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((size, size), dtype=np.float64)
    b = rng.standard_normal((size, size), dtype=np.float64)
    return a, b


def run(size: int, repeats: int, naive: bool, seed: int) -> dict:
    """Time one method ``repeats`` times and return the averaged measurements."""
    if naive and size > NAIVE_MAX_SIZE:
        raise SystemExit(
            f"Refusing to run the naive triple loop at n={size}: it is limited to "
            f"n<={NAIVE_MAX_SIZE} because its runtime grows as n^3 in Python."
        )

    a, b = make_matrices(size, seed)
    method = "naive" if naive else "numpy"
    multiply = naive_matmul if naive else numpy_matmul

    # Warm-up (one call, not timed) so first-run page faults do not pollute the
    # measurement.  Skipped for the naive version to save time.
    if not naive:
        multiply(a, b)

    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = multiply(a, b)
        times.append(time.perf_counter() - start)

    return {
        "size": size,
        "method": method,
        "time": float(np.mean(times)),
        "min_time": float(np.min(times)),
        "max_time": float(np.max(times)),
        "repeats": repeats,
        "checksum": float(result.sum()),
        "machine": platform.node(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential matrix multiplication baselines")
    parser.add_argument("--size", type=int, default=500, help="matrix dimension n (n x n)")
    parser.add_argument("--repeats", type=int, default=3, help="number of timed repetitions")
    parser.add_argument(
        "--naive",
        action="store_true",
        help=f"use the O(n^3) triple loop (only n <= {NAIVE_MAX_SIZE})",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed for A and B")
    args = parser.parse_args()

    stats = run(args.size, args.repeats, args.naive, args.seed)

    print(
        f"size={stats['size']} method={stats['method']} "
        f"time={stats['time']:.6f}s (min {stats['min_time']:.6f}s) "
        f"checksum={stats['checksum']:.6f}"
    )
    print("RESULT " + json.dumps(stats))


if __name__ == "__main__":
    main()
