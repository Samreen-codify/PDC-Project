"""One command to reproduce the whole study on your own laptop.

    python run_all.py            # full benchmark + all graphs
    python run_all.py --quick    # ~30 second smoke test

It simply runs ``benchmark.py`` and then ``plots.py`` with the same Python
interpreter, so Windows and Linux behave identically.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def step(title: str, script: str, extra: list[str]) -> None:
    print(f"\n>>> {title}")
    print(f"    {' '.join([Path(sys.executable).name, script, *extra])}", flush=True)
    code = subprocess.call([sys.executable, str(HERE / script), *extra], cwd=str(HERE))
    if code != 0:
        raise SystemExit(f"{script} failed with exit code {code}")


def parse_args() -> list[str]:
    """Return the arguments that belong to benchmark.py.

    ``--help`` is answered here; anything this parser does not know is passed
    on, so ``python run_all.py --sizes 1000 2000 --processes 2 4`` works.
    """
    parser = argparse.ArgumentParser(
        description="Run the benchmark and then draw all graphs.",
        epilog="Unrecognised options are forwarded to benchmark.py, e.g. "
               "--sizes 1000 2000 --processes 2 4 --runs 5.",
    )
    _, extra = parser.parse_known_args()
    return extra


def main() -> None:
    extra = parse_args()
    start = time.perf_counter()

    step("Step 1/2 - benchmark (sequential vs MPI)", "benchmark.py", extra)
    step("Step 2/2 - graphs", "plots.py", [])

    print(f"\nAll done in {time.perf_counter() - start:.1f}s.")
    print(f"Results: {HERE / 'results'}")
    print("  results.csv, sequential.csv, machine_info.json and 5 PNG graphs.")


if __name__ == "__main__":
    main()
