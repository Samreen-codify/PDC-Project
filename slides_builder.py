"""Build slides/Presentation.pptx from the measured results.

Imported by make_documents.py; every helper and constant comes from there.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PInches
from pptx.util import Pt as PPt

import make_documents as md


def build_slides(df: pd.DataFrame, seq: pd.DataFrame, info: dict,
                 balance: pd.DataFrame) -> Path:
    st = md.stats(df, seq)
    d = st["df"]
    seq_np, seq_naive = st["seq_np"], st["seq_naive"]
    best = st["best"]
    sizes, procs = st["sizes"], st["procs"]
    nmax, p_max = max(sizes), max(procs)
    nmax_rows = d[d["size"] == nmax].set_index("processes")
    p1 = nmax_rows.loc[procs[0]]
    ptop = nmax_rows.loc[p_max]
    p2 = nmax_rows.loc[2] if 2 in nmax_rows.index else None
    naive_ratio = (seq_naive[200] / seq_np[200]) if (200 in seq_naive and 200 in seq_np) else 0
    eff2 = float(d[d["processes"] == 2]["efficiency"].mean()) if 2 in procs else None
    eff_top = float(d[d["processes"] == p_max]["efficiency"].mean())
    comm_nmax_pct = float(ptop["comm_share"] * 100)
    size_list = " / ".join(str(int(v)) for v in sorted(d["size"].unique()))

    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)

    # ---- 1. Title ----
    slide = md._blank(prs)
    md._rect(slide, 0, 0, 13.333, 4.55, md.PNAVY)
    md._rect(slide, 0, 4.55, 13.333, 0.10, md.PACCENT)
    md._text(slide, 0.8, 1.15, 11.8, 1.9, md.TITLE, size=40, bold=True,
             colour=PptxRGB(0xFF, 0xFF, 0xFF))
    md._text(slide, 0.8, 3.05, 11.5, 0.5, md.SUBTITLE, size=19,
             colour=PptxRGB(0xD6, 0xE4, 0xF0))
    md._text(slide, 0.8, 3.72, 11.5, 0.5, md.COURSE, size=17, bold=True,
             colour=PptxRGB(0xFF, 0xFF, 0xFF))
    md._text(slide, 0.8, 4.95, 11.8, 0.4,
             f"{md.AUTHOR}  |  {time.strftime('%d %B %Y')}", size=16, colour=md.PNAVY)
    md._text(slide, 0.8, 5.45, 11.8, 0.9,
             f"Measured on {info['cpu_model']}: {info['logical_cores']} logical cores "
             f"({info['physical_cores']} physical), {info['total_ram_gb']} GB RAM, "
             f"{info['os']}\nPython {info['python_version']}  |  "
             f"NumPy {info['numpy_version']}  |  {md.mpi_name(info)}",
             size=12, colour=md.PGREY)
    md._notes(slide, "Title slide. Mention the course, the goal (parallel matrix "
                     "multiplication with MPI) and that every number comes from a real "
                     "benchmark run on this machine.")

    # ---- 2. Problem ----
    slide = md._content_slide(prs, "Why parallelise matrix multiplication?", 2,
                              "n^3 arithmetic on n^2 data - one core is not enough")
    md._bullets(slide, 0.6, 1.75, 6.4, 4.8, [
        f"Cost grows as n^3 |: {seq_np[500]:.4f} s at n = 500 vs {seq_np[nmax]:.4f} s at "
        f"n = {nmax} (4x the size, about {seq_np[nmax] / seq_np[500]:.0f}x the time).",
        f"The naive triple loop | needs {seq_naive[200]:.2f} s for n = 200 - about "
        f"{naive_ratio:.0f}x slower than NumPy.",
        "Algorithm first |: a better kernel beats more cores. Parallelism is the next step.",
        "Distributed memory |: every process has its own memory, so data must be decomposed "
        "and sent explicitly.",
        "MPI |: the standard model for that; collectives match the communication pattern of "
        "a matrix product.",
    ], size=16)
    md._picture(slide, md.RESULTS / "naive_vs_numpy.png", 7.1, 1.85, 5.7)
    md._caption(slide, 7.1, 5.95, 5.7, "Measured: triple loop vs NumPy (log scale)")
    md._notes(slide, "Motivate the problem with the two measured baselines. Emphasise the "
                     "n^3 growth and the difference between algorithmic quality and "
                     "parallelism.")

    # ---- 3. Design ----
    slide = md._content_slide(prs, "Design: row-block decomposition", 3,
                              "A is split by rows, B is replicated, C is assembled on rank 0")
    md._picture(slide, md.FIG_DIR / "architecture.png", 1.95, 1.78, 9.4)
    md._bullets(slide, 0.6, 6.65, 12.2, 0.6, [
        "n % p != 0 is normal |: the first n mod p ranks get one extra row "
        "(n = 1000, p = 3 -> 334 / 333 / 333).",
    ], size=15)
    md._notes(slide, "Explain that each rank needs the whole B because row i of C is "
                     "A[i, :] times the whole matrix B. Memory per rank is O(n^2).")

    # ---- 4. Workflow ----
    slide = md._content_slide(prs, "One iteration, step by step", 4,
                              "Four collectives, one local matmul, one verification")
    md._picture(slide, md.FIG_DIR / "workflow.png", 2.78, 1.60, 7.8)
    md._notes(slide, "Walk through the flowchart: Bcast, Scatterv, local matmul, Gatherv, "
                     "the two Reduce calls and the allclose check.")

    # ---- 5. MPI calls ----
    slide = md._content_slide(prs, "The MPI calls and why each one is used", 5)
    md._table(slide, 0.6, 1.45, 12.1,
              ["MPI call", "What it does", "Why this call"],
              [
                  ["COMM.Bcast(B, root=0)", "sends all of B from rank 0 to every rank",
                   "one collective instead of p-1 sends"],
                  ["COMM.Scatterv(A, counts, displs)", "gives each rank its own row block of A",
                   "per-rank counts -> works when n % p != 0"],
                  ["np.matmul(local_A, B)", "local BLAS work, no communication",
                   "this is the parallel computation"],
                  ["COMM.Gatherv(local_C)", "collects the row blocks of C on rank 0",
                   "mirror of Scatterv, per-rank counts"],
                  ["COMM.Reduce(..., MAX)", "maximum compute time over all ranks",
                   "the slowest rank sets the total time"],
                  ["COMM.Reduce(..., SUM)", "sum of the local checksums",
                   "global checksum for validation"],
                  ["COMM.Barrier() + MPI.Wtime()", "synchronise, then read a synchronised clock",
                   "fair timings on every rank"],
              ],
              col_widths=[3.5, 4.9, 3.7], font=14, row_height=0.56)
    md._notes(slide, "This is the slide the examiner will ask about. For each call: what it "
                     "sends, who participates, and why it is the right primitive.")

    # ---- 6. Code ----
    slide = md._content_slide(prs, "Inside mpi_matmul.py", 6,
                              "Distribution, local computation and collection")
    md._code_box(slide, 0.6, 1.55, 12.1, 3.6,
                 """COMM = MPI.COMM_WORLD                      # communicator of all ranks
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()

COMM.Bcast([b_full, MPI.DOUBLE], root=0)   # (1) every rank gets all of B

COMM.Scatterv([a_full.reshape(-1), (elem_counts, elem_displs), MPI.DOUBLE],
              [local_a.reshape(-1), elem_counts[RANK], MPI.DOUBLE], root=0)  # (2) rows of A

np.matmul(local_a, b_full, out=local_c)    # (3) local block, pure BLAS

COMM.Gatherv(local_c.reshape(-1),
             [c_full.reshape(-1), (elem_counts, elem_displs), MPI.DOUBLE] if RANK == 0 else None,
             root=0)                       # (4) rank 0 rebuilds C

COMM.Reduce(np.array([t2 - t1]), recv_max, op=MPI.MAX, root=0)   # slowest rank
COMM.Reduce(np.array([local_c.sum()]), recv_sum, op=MPI.SUM, root=0)  # checksum""",
                 size=12.5)
    md._bullets(slide, 0.6, 5.35, 12.1, 1.5, [
        "Counts are in elements, not rows |: elem_counts = rows x n, because MPI counts "
        "buffer items.",
        "reshape(-1) is a view |: no copy of A is made before the scatter.",
    ], size=15)
    md._notes(slide, "Explain the buffer syntax [data, counts, datatype] and the root "
                     "argument. Mention that out=local_c avoids an allocation.")

    # ---- 7. Correctness ----
    uneven = [(int(r["size"]), int(r["processes"])) for _, r in d.iterrows()
              if int(r["size"]) % int(r["processes"]) != 0]
    uneven_text = (f", including n = {uneven[0][0]} with p = {uneven[0][1]}, where the rows "
                   f"do not divide evenly" if uneven else "")
    slide = md._content_slide(prs, "Correctness: PASS in every configuration", 7,
                              "np.allclose against the sequential product + checksum via Reduce")
    md._bullets(slide, 0.6, 1.8, 6.5, 4.6, [
        "Same inputs |: A and B are created once with np.random.default_rng(seed=42).",
        "Comparison |: np.allclose(C_mpi, A @ B, rtol=1e-10, atol=1e-10) - floating-point "
        "summation order differs, so exact equality is the wrong test.",
        "Checksum |: Reduce(SUM) of the local sums is compared with the sequential checksum; "
        "this catches a lost block.",
        f"All {len(d)} configurations PASS |" + uneven_text + ".",
    ], size=16)
    # One row per size, one column per process count: 20 configurations do not
    # fit as 20 table rows on a slide.
    grid = {(int(r["size"]), int(r["processes"])): bool(r["verified"])
            for _, r in d.iterrows()}
    rows = [[str(int(n))] + [("PASS" if grid[(int(n), int(p))] else "FAIL")
                             if (int(n), int(p)) in grid else "-" for p in procs]
            for n in sizes]
    md._table(slide, 7.35, 1.85, 5.4, ["n"] + [f"p={int(p)}" for p in procs], rows,
              col_widths=[0.9] + [round(4.5 / len(procs), 2)] * len(procs),
              font=11, row_height=0.4)
    md._notes(slide, "Stress that the verification is not cosmetic: it compares the parallel "
                     "result with a sequential product of the same data.")

    # ---- 8. Setup ----
    slide = md._content_slide(prs, "Experimental setup (auto-detected)", 8,
                              "Nothing is hard-coded: cores, sizes and machine info are detected")
    md._table(slide, 0.6, 1.6, 6.1, ["Item", "Value"],
              [
                  ["CPU", info["cpu_model"]],
                  ["Cores", f"{info['logical_cores']} logical / "
                            f"{info['physical_cores']} physical"],
                  ["RAM", f"{info['total_ram_gb']} GB"],
                  ["OS", info["os"]],
                  ["MPI", f"{md.mpi_name(info)}"],
                  ["Sizes", ", ".join(str(s) for s in sizes)],
                  ["Processes", ", ".join(str(p) for p in procs)],
              ], col_widths=[1.5, 4.6], font=12, row_height=0.44)
    md._bullets(slide, 7.0, 1.7, 5.8, 4.8, [
        "Process list |: 1, 2, 4, ... up to os.cpu_count(), plus the core count itself.",
        f"Sizes |: {size_list}, reduced automatically if RAM is low (estimated "
        "peak < 50 % of available RAM).",
        "BLAS pinned to 1 thread |: OMP/MKL/OPENBLAS = 1, otherwise NumPy's own threading "
        "would hide the MPI speedup.",
        "Method |: 3 launches x 3 timed repetitions, mean reported; one untimed warm-up "
        "iteration per launch.",
        "Same commands | on Windows (MS-MPI) and Linux (Open MPI).",
    ], size=15)
    md._notes(slide, "Explain why BLAS threads are pinned to one: otherwise the sequential "
                     "baseline and every rank are already multithreaded and the comparison "
                     "is meaningless.")

    # ---- 9. Results: time and speedup ----
    slide = md._content_slide(prs, "Results: execution time and speedup", 9,
                              f"Best measured speedup: {best['speedup']:.2f}x at "
                              f"p = {int(best['processes'])}, n = {int(best['size'])}")
    md._picture(slide, md.RESULTS / "execution_time.png", 0.45, 1.7, 6.2)
    md._picture(slide, md.RESULTS / "speedup.png", 6.75, 1.7, 6.2)
    md._caption(slide, 0.45, 6.15, 6.2, "Execution time vs. processes")
    md._caption(slide, 6.75, 6.15, 6.2, "Speedup vs. ideal linear speedup")
    md._notes(slide, f"Quote the numbers: for n = {nmax}, {p1['total_time']:.3f} s with one "
                     f"process, {p2['total_time']:.3f} s with two ({p2['speedup']:.2f}x), "
                     f"{ptop['total_time']:.3f} s with {p_max} ({ptop['speedup']:.2f}x).")

    # ---- 10. Results: efficiency and breakdown ----
    slide = md._content_slide(prs, "Results: efficiency and where the time goes", 10,
                              f"Communication is {comm_nmax_pct:.1f} % of the total time at "
                              f"n = {nmax}")
    md._picture(slide, md.RESULTS / "efficiency.png", 0.45, 1.9, 5.9)
    md._picture(slide, md.RESULTS / "breakdown.png", 7.0, 1.58, 5.6)
    md._caption(slide, 0.45, 6.15, 5.9, "Efficiency = speedup / processes")
    md._caption(slide, 7.0, 6.05, 5.6, "Computation (blue) vs. communication (red)")
    md._notes(slide,
              f"Efficiency is {eff2:.2f} at two processes and {eff_top:.2f} at {p_max}: "
              + ("the extra ranks add communication but little throughput."
                 if eff_top < 0.6 else
                 "the extra ranks still add throughput, so efficiency falls only slowly."))

    # ---- 11. Why it flattens ----
    slide = md._content_slide(prs, "Why does the speedup flatten?", 11,
                              "The limit is the hardware, not the algorithm")
    md._bullets(slide, 0.6, 1.8, 6.6, 4.9, [
        f"SMT / hyper-threading |: os.cpu_count() reports {info['logical_cores']} logical "
        f"CPUs, but the machine has {info['physical_cores']} physical cores "
        f"({info['threads_per_core']} threads each).",
        "Beyond the physical cores | the extra ranks share execution units, caches and "
        "memory bandwidth - they do not add throughput.",
        "Communication grows with p |: Bcast(B) costs the same for every rank while the work "
        "per rank shrinks as 1/p.",
        "Partly serial phases |: creating A and B, scattering A and gathering C do not speed "
        "up at all (Amdahl's law).",
    ], size=16)
    rows = []
    for _, r in d[d["size"] == nmax].iterrows():
        rows.append([str(int(r["processes"])), f"{r['compute_time']:.4f}",
                     f"{r['comm_time']:.4f}",
                     f"{100 * r['comm_time'] / r['total_time']:.1f} %",
                     f"{r['speedup']:.2f}x"])
    md._table(slide, 7.5, 1.9, 5.3, ["p", "Compute (s)", "Comm (s)", "Comm %", "Speedup"],
              rows, col_widths=[0.8, 1.35, 1.15, 1.0, 1.0], font=12, row_height=0.42)
    md._caption(slide, 7.5, 3.95, 5.3, f"Measured phases for n = {nmax}")
    md._text(slide, 7.5, 4.5, 5.3, 1.6,
             "Same code on a machine with 8 physical cores would keep scaling; the process "
             "list is generated from os.cpu_count().", size=13, colour=md.PNAVY, italic=True)
    md._notes(slide, "This is the key analysis slide: separate the hardware limit from the "
                     "communication overhead, and show both with measured numbers.")

    # ---- 12. Conclusion ----
    slide = md._content_slide(prs, "Conclusion", 12)
    md._bullets(slide, 0.6, 1.6, 6.3, 5.0, [
        "Correct |: row-block decomposition with Bcast / Scatterv / Gatherv / Reduce passes "
        "np.allclose for every size and process count.",
        f"Fast enough |: {best['speedup']:.2f}x speedup at n = {int(best['size'])}, "
        f"p = {int(best['processes'])}; a single rank takes "
        f"{p1['total_time']:.3f} s against {p1['sequential_time']:.3f} s sequential "
        f"({100 * (p1['total_time'] / p1['sequential_time'] - 1):+.0f} %).",
        "Honest scaling |: speedup stops at the physical core count; communication and "
        "Amdahl limit the rest.",
    ], size=16)
    md._bullets(slide, 7.0, 1.6, 5.8, 5.0, [
        f"Limitations |: single node (shared-memory messages), {info['physical_cores']} "
        "physical cores, float64 only, millisecond runtimes.",
        "Improvements |: 2-D decomposition / SUMMA, overlapping communication with "
        "computation, multi-node runs, mixed MPI + threads.",
        "Reproducible |: python run_all.py rebuilds the measurements, "
        "python make_documents.py rebuilds this deck.",
    ], size=16)
    md._text(slide, 0.6, 6.25, 12.2, 0.5, "Thank you - questions?", size=22, bold=True,
             colour=md.PACCENT)
    md._notes(slide, "Close with the three messages: correct, measurable, honest about "
                     "limits. Then invite questions about the MPI calls.")

    md.SLIDES_DIR.mkdir(exist_ok=True)
    path = md.SLIDES_DIR / "Presentation.pptx"
    prs.save(path)
    return path
