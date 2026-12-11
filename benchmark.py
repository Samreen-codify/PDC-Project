"""Benchmark driver: sequential baseline vs. MPI, on this machine.

For every matrix size and every process count the driver launches the real
programs with ``subprocess`` (exactly as a user would type them):

    python sequential.py --size N --repeats 3
    mpiexec -n P python mpi_matmul.py --size N --repeats 3

Each configuration is launched ``--runs`` times (default 3) and the mean is
reported.  BLAS threading is pinned to one thread (OMP/MKL/OPENBLAS = 1) so the
comparison measures MPI parallelism only and not a multithreaded BLAS.

Everything is auto-detected at run time: core count, process counts, matrix
sizes (memory-safe) and machine description.  Results are written to

    results/results.csv          main table (one row per size x processes)
    results/sequential.csv       naive triple loop vs NumPy baseline
    results/machine_info.json    CPU / RAM / OS description

Usage
-----
    python benchmark.py                 # full benchmark, auto-sized
    python benchmark.py --quick         # fast smoke test
    python benchmark.py --sizes 500 1000 --processes 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

import sysinfo

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# Pin BLAS/OpenMP to a single thread.  Without this, NumPy's own multithreading
# would already use all cores inside one rank and hide the MPI speedup.
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def build_env() -> dict:
    """Environment for every child process (threads pinned to 1)."""
    env = os.environ.copy()
    env.update(THREAD_ENV)
    # Open MPI refuses to run as root unless these two variables are set.  They
    # are harmless on Windows and on normal user accounts.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def find_mpiexec() -> str:
    """Locate the MPI launcher on Linux (Open MPI/MPICH) or Windows (MS-MPI)."""
    for name in ("mpiexec", "mpiexec.exe", "mpirun"):
        found = shutil.which(name)
        if found:
            return found
    if os.name == "nt":
        for candidate in (
            Path(os.environ.get("MSMPI_BIN", r"C:\Program Files\Microsoft MPI\Bin")) / "mpiexec.exe",
            Path(r"C:\Program Files (x86)\Microsoft SDKs\MPI") / "mpiexec.exe",
        ):
            if candidate.exists():
                return str(candidate)
    raise SystemExit(
        "Could not find mpiexec.\n"
        "  Linux : sudo apt install openmpi-bin  (then: pip install mpi4py)\n"
        "  Windows: install MS-MPI runtime + SDK, then reopen the terminal."
    )


def launcher_flavor(exe: str, env: dict) -> str:
    """Identify the MPI implementation so we can pass the right extra flags."""
    try:
        out = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, env=env, timeout=30
        )
        text = (out.stdout + out.stderr).lower()
    except Exception:
        text = ""
    if "open mpi" in text or "openrte" in text:
        return "openmpi"
    if "microsoft" in text or "ms-mpi" in text:
        return "msmpi"
    if "mpich" in text:
        return "mpich"
    # MS-MPI's launcher prints its usage instead of a version string, so fall
    # back on the install path and, finally, on the platform.
    if "microsoft mpi" in exe.lower() or "msmpi" in exe.lower():
        return "msmpi"
    if os.name == "nt":
        return "msmpi"
    return "unknown"


def mpi_command(exe: str, flavor: str, processes: int, script: str, args: list[str]) -> list[str]:
    """Build the launcher command line.

    Windows / MS-MPI : mpiexec -n P python script.py ...
    Linux / Open MPI : mpiexec --oversubscribe -n P python script.py ...
    ``--oversubscribe`` only matters inside containers where the launcher sees
    fewer "slots" than ``os.cpu_count()``; it is ignored otherwise.
    """
    cmd = [exe]
    if flavor == "openmpi":
        cmd.append("--oversubscribe")
    cmd += ["-n", str(processes), sys.executable, str(HERE / script)]
    return cmd + args


def run_command(cmd: list[str], env: dict, timeout: float) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(HERE),
        timeout=timeout,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def parse_result(stdout: str) -> dict | None:
    """Extract the ``RESULT {json}`` line printed by the child program."""
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    return None


def timed_runs(
    cmd: list[str], env: dict, runs: int, timeout: float
) -> tuple[list[dict], str | None]:
    """Launch ``cmd`` ``runs`` times and return the parsed results."""
    collected: list[dict] = []
    error = None
    for attempt in range(1, runs + 1):
        try:
            code, out, err = run_command(cmd, env, timeout)
        except subprocess.TimeoutExpired:
            error = f"timeout after {timeout:.0f}s"
            print(f"      attempt {attempt}: {error}", flush=True)
            continue
        result = parse_result(out)
        if code != 0 or result is None:
            error = (err.strip().splitlines() or ["unknown error"])[-1]
            print(f"      attempt {attempt} failed (exit {code}): {error}", flush=True)
            continue
        collected.append(result)
    return collected, error


def mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="MPI matrix multiplication benchmark")
    parser.add_argument("--sizes", type=int, nargs="*", help="matrix sizes (default: auto)")
    parser.add_argument("--processes", type=int, nargs="*", help="process counts (default: auto)")
    parser.add_argument("--runs", type=int, default=3, help="launches per configuration")
    parser.add_argument("--repeats", type=int, default=3, help="timed repetitions inside each launch")
    parser.add_argument("--quick", action="store_true", help="tiny smoke test (300, 500) x (1, 2)")
    parser.add_argument("--no-naive", action="store_true", help="skip the slow triple-loop comparison")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    env = build_env()
    info = sysinfo.machine_info()
    info["mpiexec"] = find_mpiexec()
    info["mpi_flavor"] = launcher_flavor(info["mpiexec"], env)

    sizes = args.sizes or sysinfo.choose_matrix_sizes()
    processes = args.processes or sysinfo.choose_process_counts()
    if args.quick:
        sizes, processes = args.sizes or [300, 500], args.processes or [1, 2]

    print("=" * 78)
    print("Distributed Matrix Multiplication using MPI - benchmark")
    print("=" * 78)
    print(f"CPU        : {info['cpu_model']}")
    print(f"cores      : {info['logical_cores']} logical, "
          f"{info.get('physical_cores')} physical (os.cpu_count() drives the process list)")
    print(f"RAM        : {info['total_ram_gb']} GB total, {info['available_ram_gb']} GB available")
    print(f"OS         : {info['os_detail']}")
    print(f"launcher   : {info['mpiexec']} ({info['mpi_flavor']})")
    print(f"sizes      : {sizes}")
    print(f"processes  : {processes}")
    print(f"runs/config: {args.runs} launches x {args.repeats} timed repetitions")
    print("=" * 78, flush=True)

    (RESULTS / "machine_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. Sequential baselines (NumPy, one BLAS thread)
    # ------------------------------------------------------------------
    sequential: dict[int, float] = {}
    seq_rows = []
    print("\n[1/3] Sequential NumPy baseline", flush=True)
    for n in sizes:
        timeout = max(120.0, n * 0.5)
        results, err = timed_runs(
            [sys.executable, str(HERE / "sequential.py"), "--size", str(n),
             "--repeats", str(args.repeats)],
            env, args.runs, timeout,
        )
        if not results:
            print(f"  n={n}: FAILED ({err}) - size skipped", flush=True)
            continue
        t = mean([r["time"] for r in results])
        sequential[n] = t
        seq_rows.append({"size": n, "method": "numpy", "time": t,
                         "std": float(statistics.pstdev([r["time"] for r in results])),
                         "runs": len(results)})
        print(f"  n={n:<5d} {t:8.4f} s   ({len(results)} runs)", flush=True)

    # Naive triple loop on small matrices: shows why the algorithm matters.
    if not args.no_naive:
        print("\n[1b ] Naive triple loop (small sizes only)", flush=True)
        for n in (50, 100, 150, 200):
            if n > 200:
                continue
            results, err = timed_runs(
                [sys.executable, str(HERE / "sequential.py"), "--size", str(n),
                 "--repeats", "1", "--naive"],
                env, 1, max(300.0, n * 4),
            )
            if not results:
                print(f"  n={n}: FAILED ({err})", flush=True)
                continue
            t = results[0]["time"]
            seq_rows.append({"size": n, "method": "naive", "time": t, "std": 0.0, "runs": 1})
            print(f"  n={n:<5d} {t:8.4f} s   (pure Python triple loop)", flush=True)

        # Also measure NumPy at the same small sizes for a fair side-by-side.
        for n in (50, 100, 150, 200):
            if any(r["size"] == n and r["method"] == "numpy" for r in seq_rows):
                continue
            results, _ = timed_runs(
                [sys.executable, str(HERE / "sequential.py"), "--size", str(n),
                 "--repeats", str(args.repeats)],
                env, args.runs, 120,
            )
            if results:
                seq_rows.append({"size": n, "method": "numpy",
                                 "time": mean([r["time"] for r in results]),
                                 "std": 0.0, "runs": len(results)})

    if seq_rows:
        pd.DataFrame(seq_rows).sort_values(["method", "size"]).to_csv(
            RESULTS / "sequential.csv", index=False
        )

    # ------------------------------------------------------------------
    # 2. MPI runs
    # ------------------------------------------------------------------
    print("\n[2/3] MPI runs", flush=True)
    rows = []
    balance_rows = []
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for n in sizes:
        if n not in sequential:
            continue
        for p in processes:
            if p > n:
                print(f"  n={n} p={p}: skipped (more processes than rows)", flush=True)
                continue
            cmd = mpi_command(info["mpiexec"], info["mpi_flavor"], p, "mpi_matmul.py",
                              ["--size", str(n), "--repeats", str(args.repeats)])
            timeout = max(180.0, n * 1.0)
            print(f"  n={n:<5d} p={p:<3d} ...", end=" ", flush=True)
            results, err = timed_runs(cmd, env, args.runs, timeout)
            if not results:
                print(f"FAILED ({err})", flush=True)
                continue

            total = mean([r["total_time"] for r in results])
            compute = mean([r["compute_time"] for r in results])
            comm = mean([r["comm_time"] for r in results])
            verified = all(r["verified"] for r in results)
            # Per-rank compute times: evidence for the load-balance analysis.
            first = results[0]
            for rank, (nrows, ctime) in enumerate(
                zip(first.get("rows_per_rank", []), first.get("per_rank_compute", []))
            ):
                balance_rows.append({
                    "size": n, "processes": p, "rank": rank,
                    "rows": nrows, "compute_time": ctime,
                })

            rows.append({
                "size": n,
                "processes": p,
                "total_time": total,
                "compute_time": compute,
                "comm_time": comm,
                "speedup": sequential[n] / total if total > 0 else float("nan"),
                "efficiency": (sequential[n] / total) / p if total > 0 else float("nan"),
                "sequential_time": sequential[n],
                "dist_time": mean([r["dist_time"] for r in results]),
                "gather_time": mean([r["gather_time"] for r in results]),
                "verified": verified,
                "checksum": results[0].get("checksum"),
                "expected_checksum": results[0].get("expected_checksum"),
                "runs": len(results),
                "repeats": args.repeats,
                "timestamp": timestamp,
                "hostname": info["hostname"],
                "cores": info["logical_cores"],
                "physical_cores": info.get("physical_cores"),
            })
            print(f"total {total:8.4f}s  compute {compute:8.4f}s  comm {comm:8.4f}s  "
                  f"speedup {sequential[n] / total:5.2f}x  "
                  f"{'PASS' if verified else 'FAIL'}", flush=True)

    if not rows:
        raise SystemExit("No MPI result was collected - check the errors above.")

    df = pd.DataFrame(rows)
    ordered = ["size", "processes", "total_time", "compute_time", "comm_time",
               "speedup", "efficiency"]
    df = df[ordered + [c for c in df.columns if c not in ordered]]
    df.to_csv(RESULTS / "results.csv", index=False)

    if balance_rows:
        pd.DataFrame(balance_rows).to_csv(RESULTS / "load_balance.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Summary
    # ------------------------------------------------------------------
    print("\n[3/3] Summary", flush=True)
    print(df[["size", "processes", "total_time", "speedup", "efficiency", "verified"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved {len(df)} rows to {RESULTS / 'results.csv'}", flush=True)

    failures = df[~df["verified"]]
    if not failures.empty:
        print(f"WARNING: {len(failures)} configuration(s) failed verification!", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
