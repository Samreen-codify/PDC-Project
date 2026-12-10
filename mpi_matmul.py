"""Distributed matrix multiplication with MPI (mpi4py).

Algorithm (row-block decomposition)
-----------------------------------
    C = A @ B, with A, B, C being n x n float64 matrices.

* Rank 0 owns the full matrices A and B and creates them with a fixed seed, so
  every experiment multiplies exactly the same data.
* ``Bcast``   : B is broadcast from rank 0 to every rank.  Every worker needs the
  whole B (each row of C needs every column of B), so a one-to-all broadcast is
  the natural collective: one message, no per-rank sends.
* ``Scatterv``: the rows of A are dealt out to the ranks.  The "v" (vector)
  variant is used because n is usually *not* divisible by the number of
  processes, so ranks may receive different numbers of rows.
* Local work : each rank computes its own block of rows, ``local_C = local_A @ B``.
  This step is pure NumPy/BLAS and contains no communication.
* ``Gatherv`` : the blocks of C are collected back on rank 0, again with
  per-rank counts because the blocks can differ in size.
* ``Reduce``  : two meaningful reductions are used
    - ``MPI.MAX`` of each rank's compute time -> the slowest rank (critical path),
    - ``MPI.SUM`` of each rank's partial checksum -> global checksum, which is
      validated against the sequential result.
* Timing uses ``MPI.Wtime()``, a monotonic wall clock that is synchronised
  across ranks, and communication is measured separately from computation.

Run examples
------------
    mpiexec -n 4 python mpi_matmul.py --size 1000 --repeats 3
    mpiexec -n 3 python mpi_matmul.py --size 1000      # non-divisible row split

One machine readable line is printed by rank 0::

    RESULT {"size": 1000, "processes": 4, "total_time": ..., ...}
"""

from __future__ import annotations

import argparse
import json
import platform
import sys

import numpy as np
from mpi4py import MPI

# ---------------------------------------------------------------------------
# MPI handles.  COMM_WORLD is the group of all processes started by mpiexec.
# ---------------------------------------------------------------------------
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()   # 0 .. size-1, identifies this process
SIZE = COMM.Get_size()   # total number of processes given to mpiexec -n


def split_rows(n: int, processes: int) -> tuple[list[int], list[int]]:
    """Split ``n`` matrix rows over ``processes`` ranks, as evenly as possible.

    Rows that cannot be divided equally are given one-by-one to the lowest
    ranks, so the largest block differs from the smallest by at most one row.
    Example for n=10, p=3: counts = [4, 3, 3].

    Returns
    -------
    counts : list[int]
        Number of *rows* each rank owns.
    displs : list[int]
        Starting row index of each rank inside the full matrix.
    """
    base, remainder = divmod(n, processes)
    counts = [base + (1 if r < remainder else 0) for r in range(processes)]
    displs = []
    offset = 0
    for count in counts:
        displs.append(offset)
        offset += count
    return counts, displs


def build_matrices(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Create A and B on rank 0 with a fixed seed (reproducible experiments)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n), dtype=np.float64)
    b = rng.standard_normal((n, n), dtype=np.float64)
    return a, b


def one_iteration(buffers: dict, elem_counts: list[int], elem_displs: list[int],
                  my_rows: int) -> dict:
    """Run one full distributed multiplication and return its timings.

    The phases are timed separately with ``MPI.Wtime()``:

    ``t0 -> t1``  distribution (Bcast of B + Scatterv of A)
    ``t1 -> t2``  computation  (local matmul, no communication)
    ``t2 -> t4``  collection   (Gatherv of C + the two Reduce calls)
    """
    a_full = buffers["a"]
    b_full = buffers["b"]
    local_a = buffers["local_a"]
    local_c = buffers["local_c"]
    c_full = buffers["c"]

    # ---------------------------------------------------------------
    # 1. Bcast: send B from rank 0 to everybody.
    #    ``[buffer, datatype]`` describes the buffer; on rank 0 the same array
    #    acts as the send buffer, on the other ranks it is filled in place.
    #    One collective call replaces SIZE-1 point-to-point sends.
    # ---------------------------------------------------------------
    t0 = MPI.Wtime()
    COMM.Bcast([b_full, MPI.DOUBLE], root=0)

    # ---------------------------------------------------------------
    # 2. Scatterv: deal out the rows of A.
    #    Send side (rank 0 only): [A, (element counts, element displs), type]
    #    Recv side (every rank) : [local_a, my element count, type]
    #    Counts differ per rank, which is exactly why Scatterv is needed;
    #    plain Scatter only works when n % SIZE == 0.
    #    A.reshape(-1) is a flat *view* of the matrix, so no copy is made.
    # ---------------------------------------------------------------
    if RANK == 0:
        send_a = [a_full.reshape(-1), (elem_counts, elem_displs), MPI.DOUBLE]
    else:
        send_a = None
    COMM.Scatterv(send_a, [local_a.reshape(-1), elem_counts[RANK], MPI.DOUBLE], root=0)
    t1 = MPI.Wtime()

    # ---------------------------------------------------------------
    # 3. Local computation: this rank's rows of C = local_A @ B.
    #    Pure NumPy (BLAS), no MPI call -> this is the parallel work.
    #    ``out=local_c`` reuses the receive buffer instead of allocating.
    # ---------------------------------------------------------------
    if my_rows > 0:
        np.matmul(local_a, b_full, out=local_c)
    t2 = MPI.Wtime()

    # ---------------------------------------------------------------
    # 4. Gatherv: collect the row blocks of C on rank 0.
    #    Mirror image of Scatterv, again with per-rank counts.
    # ---------------------------------------------------------------
    if RANK == 0:
        recv_c = [c_full.reshape(-1), (elem_counts, elem_displs), MPI.DOUBLE]
    else:
        recv_c = None
    COMM.Gatherv(local_c.reshape(-1), recv_c, root=0)
    t3 = MPI.Wtime()

    # ---------------------------------------------------------------
    # 5. Reduce #1: maximum of the local compute times.
    #    Root learns the critical path of the run.  MAX is the correct
    #    operator because a parallel program cannot finish faster than its
    #    slowest rank.  A 1-element NumPy array is used as the message buffer.
    # ---------------------------------------------------------------
    local_compute = t2 - t1
    send_max = np.array([local_compute], dtype=np.float64)
    recv_max = np.zeros(1, dtype=np.float64)
    COMM.Reduce(send_max, recv_max, op=MPI.MAX, root=0)

    # ---------------------------------------------------------------
    # 6. Reduce #2: sum of the local checksums.
    #    The global checksum must match the checksum of the sequential
    #    result; this catches a wrong row split or a lost block.
    # ---------------------------------------------------------------
    send_sum = np.array([float(local_c.sum())], dtype=np.float64)
    recv_sum = np.zeros(1, dtype=np.float64)
    COMM.Reduce(send_sum, recv_sum, op=MPI.SUM, root=0)
    t4 = MPI.Wtime()

    return {
        "dist": t1 - t0,
        "compute": float(recv_max[0]) if RANK == 0 else local_compute,
        "gather": (t3 - t2) + (t4 - t3),   # Gatherv + both reductions
        "total": t4 - t0,
        "checksum": float(recv_sum[0]) if RANK == 0 else 0.0,
        "local_compute": local_compute,
    }


def multiply_mpi(n: int, repeats: int, seed: int, verify: bool, warmup: int = 1) -> dict:
    """Run the distributed multiplication and return averaged timings.

    ``warmup`` untimed iterations run first.  The first iteration of an MPI
    program pays extra costs (lazy page allocation of the receive buffers, first
    touch of B, MPI internal buffer growth).  Excluding it from the measurement
    is standard practice and keeps the comparison with the sequential baseline
    fair - the baseline warms up too.
    """
    # --- 0. Prepare the data ------------------------------------------------
    # Only rank 0 allocates and fills the full matrices; the other ranks start
    # with an empty receive buffer that Bcast will fill.
    if RANK == 0:
        a_full, b_full = build_matrices(n, seed)
    else:
        a_full = None
        b_full = np.empty((n, n), dtype=np.float64)

    row_counts, row_displs = split_rows(n, SIZE)
    my_rows = row_counts[RANK]

    # Element (not row) counts, because Scatterv/Gatherv count buffer items.
    elem_counts = [count * n for count in row_counts]
    elem_displs = [disp * n for disp in row_displs]

    # Each rank receives its own block of A, stored as (my_rows, n).  The block
    # can legitimately be empty when processes > rows.
    buffers = {
        "a": a_full,
        "b": b_full,
        "local_a": np.empty((my_rows, n), dtype=np.float64),
        "local_c": np.empty((my_rows, n), dtype=np.float64),
        "c": np.empty((n, n), dtype=np.float64) if RANK == 0 else None,
    }

    # Align the ranks before the first measurement.
    COMM.Barrier()
    t_start_all = MPI.Wtime()

    for _ in range(warmup):
        one_iteration(buffers, elem_counts, elem_displs, my_rows)

    timed = [one_iteration(buffers, elem_counts, elem_displs, my_rows)
             for _ in range(repeats)]

    wall = MPI.Wtime() - t_start_all

    verified = False
    expected_checksum = None
    if RANK == 0 and verify:
        # Compare with the sequential product computed by the same NumPy build
        # (single-threaded through the OMP/MKL/OPENBLAS variables that
        # benchmark.py sets).  np.allclose handles the unavoidable
        # floating-point summation-order differences.
        reference = a_full @ b_full
        verified = bool(np.allclose(buffers["c"], reference, rtol=1e-10, atol=1e-10))
        expected_checksum = float(reference.sum())

    # --- Diagnostic gather (outside the timed region) -----------------------
    # Collect every rank's compute time so the report can discuss load balance.
    # This runs after the last timed iteration, so it never affects timings.
    all_compute = COMM.gather(timed[-1]["local_compute"], root=0)

    if RANK != 0:
        return {}

    totals = [t["total"] for t in timed]
    computes = [t["compute"] for t in timed]
    mean_total = float(np.mean(totals))
    mean_compute = float(np.mean(computes))

    return {
        "size": n,
        "processes": SIZE,
        "total_time": mean_total,
        "compute_time": mean_compute,
        # Everything that is not local computation: distribution, collection,
        # reductions and waiting at the synchronisation points.
        "comm_time": mean_total - mean_compute,
        "dist_time": float(np.mean([t["dist"] for t in timed])),
        "gather_time": float(np.mean([t["gather"] for t in timed])),
        "wall_time_all_repeats": float(wall),
        "repeats": repeats,
        "warmup": warmup,
        "verified": verified,
        "checksum": timed[-1]["checksum"],
        "expected_checksum": expected_checksum,
        "rows_per_rank": row_counts,
        "per_rank_compute": [float(x) for x in all_compute],
        "machine": platform.node(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MPI row-block matrix multiplication")
    parser.add_argument("--size", type=int, default=1000, help="matrix dimension n (n x n)")
    parser.add_argument("--repeats", type=int, default=3, help="timed repetitions")
    parser.add_argument("--warmup", type=int, default=1, help="untimed warm-up iterations")
    parser.add_argument("--seed", type=int, default=42, help="random seed for A and B")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the sequential cross-check (saves one sequential matmul)",
    )
    args = parser.parse_args()

    result = multiply_mpi(args.size, args.repeats, args.seed,
                          verify=not args.no_verify, warmup=args.warmup)

    # Only rank 0 prints, so benchmark output parsing is unambiguous.
    if RANK == 0:
        status = "PASS" if result["verified"] else ("SKIPPED" if args.no_verify else "FAIL")
        print(
            f"size={result['size']} processes={result['processes']} "
            f"total={result['total_time']:.6f}s compute={result['compute_time']:.6f}s "
            f"comm={result['comm_time']:.6f}s rows={result['rows_per_rank']} "
            f"checksum={result['checksum']:.6f} -> {status}",
            flush=True,
        )
        print("RESULT " + json.dumps(result), flush=True)

        if status == "FAIL":
            print("ERROR: MPI result does not match the sequential reference.",
                  file=sys.stderr, flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
