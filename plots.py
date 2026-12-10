"""Turn results/results.csv into the graphs used in the report and slides.

Every figure is written to ``results/`` as a PNG at 150 dpi:

    execution_time.png   execution time vs. number of processes (one line per size)
    speedup.png          measured speedup vs. ideal linear speedup
    efficiency.png       parallel efficiency (speedup / processes)
    breakdown.png        stacked computation vs. communication time per process count
    naive_vs_numpy.png   naive triple loop vs. NumPy baseline (small sizes)

Run:  python plots.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers and in CI
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    })


def plot_execution_time(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (size, group) in enumerate(df.groupby("size")):
        ax.plot(group["processes"], group["total_time"], marker="o",
                label=f"n = {size}", color=COLORS[i % len(COLORS)])
    ax.set_xlabel("Number of MPI processes")
    ax.set_ylabel("Execution time (s)")
    ax.set_title("Execution time vs. number of processes")
    ax.set_xticks(sorted(df["processes"].unique()))
    ax.legend()
    fig.savefig(RESULTS / "execution_time.png")
    plt.close(fig)


def plot_speedup(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    procs = sorted(df["processes"].unique())
    ax.plot(procs, procs, "k--", linewidth=1, label="Ideal (linear) speedup")
    for i, (size, group) in enumerate(df.groupby("size")):
        ax.plot(group["processes"], group["speedup"], marker="s",
                label=f"n = {size}", color=COLORS[i % len(COLORS)])
    ax.set_xlabel("Number of MPI processes")
    ax.set_ylabel("Speedup  S(p) = T_seq / T_par")
    ax.set_title("Speedup vs. number of processes")
    ax.set_xticks(procs)
    ax.legend()
    fig.savefig(RESULTS / "speedup.png")
    plt.close(fig)


def plot_efficiency(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    procs = sorted(df["processes"].unique())
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1, label="Ideal efficiency")
    for i, (size, group) in enumerate(df.groupby("size")):
        ax.plot(group["processes"], group["efficiency"], marker="^",
                label=f"n = {size}", color=COLORS[i % len(COLORS)])
    ax.set_xlabel("Number of MPI processes")
    ax.set_ylabel("Efficiency  E(p) = S(p) / p")
    ax.set_title("Parallel efficiency vs. number of processes")
    ax.set_xticks(procs)
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.savefig(RESULTS / "efficiency.png")
    plt.close(fig)


def plot_breakdown(df: pd.DataFrame) -> None:
    sizes = sorted(df["size"].unique())
    rows = 1 if len(sizes) <= 2 else 2
    cols = len(sizes) if len(sizes) <= 2 else (len(sizes) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), squeeze=False)
    for ax, size in zip(axes.ravel(), sizes):
        group = df[df["size"] == size]
        x = range(len(group))
        ax.bar(x, group["compute_time"], label="Computation", color="#1f77b4")
        ax.bar(x, group["comm_time"], bottom=group["compute_time"],
               label="Communication", color="#d62728")
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(int(p)) for p in group["processes"]])
        ax.set_xlabel("Processes")
        ax.set_ylabel("Time (s)")
        ax.set_title(f"n = {size}")
    axes[0][0].legend(loc="upper right")
    fig.suptitle("Computation vs. communication time (stacked total)", y=1.02)
    fig.savefig(RESULTS / "breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_naive_vs_numpy() -> None:
    path = RESULTS / "sequential.csv"
    if not path.exists():
        return
    seq = pd.read_csv(path)
    naive = seq[seq["method"] == "naive"].sort_values("size")
    numpy = seq[seq["method"] == "numpy"].sort_values("size")
    if naive.empty or numpy.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(naive["size"], naive["time"], marker="o", color="#d62728",
            label="Naive triple loop (Python)")
    common = numpy[numpy["size"].isin(naive["size"])]
    if not common.empty:
        ax.plot(common["size"], common["time"], marker="s", color="#1f77b4",
                label="NumPy (BLAS, 1 thread)")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix size n")
    ax.set_ylabel("Time (s, log scale)")
    ax.set_title("Why the algorithm matters: naive triple loop vs. NumPy")
    ax.legend()
    fig.savefig(RESULTS / "naive_vs_numpy.png")
    plt.close(fig)


def main() -> None:
    argparse.ArgumentParser(
        description="Draw the five graphs from results/results.csv into results/."
    ).parse_args()
    _style()
    path = RESULTS / "results.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - run `python benchmark.py` first.")

    df = pd.read_csv(path)
    plot_execution_time(df)
    plot_speedup(df)
    plot_efficiency(df)
    plot_breakdown(df)
    plot_naive_vs_numpy()

    produced = sorted(p.name for p in RESULTS.glob("*.png"))
    print("Saved figures:", ", ".join(produced))


if __name__ == "__main__":
    main()
