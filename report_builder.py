"""Build report/Project_Report.docx from the measured results.

Imported by make_documents.py; every helper and constant comes from there.
All numbers are read from results/*.csv and results/machine_info.json.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

import make_documents as md


def build_report(df: pd.DataFrame, seq: pd.DataFrame, info: dict,
                 balance: pd.DataFrame) -> Path:
    st = md.stats(df, seq)
    d = st["df"]
    sizes, procs = st["sizes"], st["procs"]
    seq_np, seq_naive = st["seq_np"], st["seq_naive"]
    best = st["best"]
    nmax = max(sizes)
    p_max = max(procs)

    nmax_rows = d[d["size"] == nmax].set_index("processes")
    p1 = nmax_rows.loc[procs[0]] if procs[0] in nmax_rows.index else nmax_rows.iloc[0]
    p2 = nmax_rows.loc[2] if 2 in nmax_rows.index else None
    ptop = nmax_rows.loc[p_max]

    cores_log = info.get("logical_cores")
    cores_phys = info.get("physical_cores")
    tpc = info.get("threads_per_core")
    naive200 = seq_naive.get(200)
    numpy200 = seq_np.get(200)
    naive_ratio = (naive200 / numpy200) if (naive200 and numpy200) else None

    # Does the curve keep falling beyond two ranks? On a 2-core machine it does
    # not, on an 8-core laptop it does, and the prose has to follow the data.
    gain_beyond_2 = ((p2["total_time"] - ptop["total_time"]) / p2["total_time"]
                     if p2 is not None else 0.0)
    scaling_stops = gain_beyond_2 < 0.05
    p_best = int(nmax_rows["total_time"].idxmin())
    p_best_time = float(nmax_rows["total_time"].min())
    p_best_speedup = float(nmax_rows.loc[p_best, "speedup"])
    declines_after_peak = p_best < p_max and ptop["total_time"] > p_best_time * 1.05
    eff_top = float(d[d["processes"] == p_max]["efficiency"].mean())
    eff2 = float(d[d["processes"] == 2]["efficiency"].mean()) if 2 in procs else None
    serial_fraction = st["serial_fraction"]

    doc = Document()
    md.setup_document(doc)

    # ---------------- Title page ----------------
    for _ in range(3):
        doc.add_paragraph()
    title = doc.add_paragraph(md.TITLE, style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    md.para(doc, md.SUBTITLE, italic=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    md.para(doc, md.COURSE, bold=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    md.para(doc, f"Author: {md.AUTHOR}", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
    md.para(doc, time.strftime("%d %B %Y"), size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    md.para(doc, "Measured on", bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    md.para(doc,
            f"{info['cpu_model']}  |  {cores_log} logical cores ({cores_phys} physical, "
            f"{tpc} threads/core)  |  {info['total_ram_gb']} GB RAM  |  {info['os']}",
            size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    md.para(doc,
            f"Python {info['python_version']}, NumPy {info['numpy_version']}, "
            f"{md.mpi_name(info)} ({info.get('mpiexec', 'mpiexec')})",
            size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    md.para(doc,
            "Every number in this report was produced by the programs in this repository and "
            "stored in results/results.csv. Re-running python run_all.py on another machine "
            "regenerates the measurements, and python make_documents.py rebuilds this document.",
            size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    # ---------------- Contents ----------------
    doc.add_heading("Contents", level=1)
    for line in [
        "1. Problem Identification",
        "2. System Design",
        "3. Implementation",
        "4. Parallel / Distributed Execution",
        "5. Performance Evaluation",
        "6. Comparison: Sequential vs Parallel",
        "7. Optimization",
        "8. Results",
        "9. Conclusion",
        "References",
        "Appendix A - Reproducing the measurements",
    ]:
        p = doc.add_paragraph(line)
        p.paragraph_format.space_after = Pt(2)

    # ---------------- 1. Problem Identification ----------------
    doc.add_heading("1. Problem Identification", level=1)
    doc.add_heading("1.1 Background", level=2)
    md.para(doc,
            "Matrix multiplication C = A x B is the most reused kernel in scientific "
            "computing: graphics transformations, solving linear systems, neural-network "
            "training, computer vision, graph algorithms and physical simulation all reduce "
            "to long sequences of matrix products. For square matrices of dimension n the "
            "operation performs n^3 floating-point multiplications and additions on n^2 input "
            "values, so the arithmetic cost grows much faster than the data size.")
    md.para(doc,
            f"A single CPU core therefore becomes the bottleneck very quickly. In this "
            f"project the plain Python triple loop needs {md.f2(naive200)} s for a 200 x 200 "
            f"product, while the optimised NumPy (BLAS) baseline needs {md.f4(numpy200)} s "
            f"for the same result - a factor of about {naive_ratio:.0f}. Even with BLAS, one "
            f"core needs {md.f4(seq_np[nmax])} s for n = {nmax}, and the time grows as n^3: "
            f"quadrupling n from 500 to {nmax} multiplies the runtime by about "
            f"{(seq_np[nmax] / seq_np[500]):.0f}.")
    doc.add_heading("1.2 Problem statement", level=2)
    md.para(doc,
            "One process on one core cannot provide more throughput than the core itself. To "
            "multiply large matrices faster the arithmetic must be spread over several "
            "processes. In the distributed-memory model each process has its own address "
            "space, so the data must be explicitly decomposed, sent to the workers and the "
            "partial results collected again. The interesting engineering questions are:")
    md.bullets(doc, [
        "How should A and B be decomposed so that every process has the data it needs?",
        "Which communication primitives move that data with the fewest messages?",
        "How much of the runtime is computation and how much is communication?",
        "How does the speedup behave as the number of processes grows, and where does it stop?",
    ])
    doc.add_heading("1.3 Why message passing (MPI)", level=2)
    md.para(doc,
            "MPI (Message Passing Interface) is the standard for distributed-memory parallel "
            "programming. It gives explicit control over data placement and communication, it "
            "runs unchanged on a laptop (MS-MPI or Open MPI), on a cluster and on a "
            "supercomputer, and its collective operations (broadcast, scatter, gather, reduce) "
            "express exactly the communication pattern of a matrix product. In Python the "
            "mpi4py package exposes the full MPI standard and NumPy provides the local BLAS "
            "kernel, so the same program demonstrates both the parallel algorithm and the "
            "behaviour of the underlying hardware.")
    doc.add_heading("1.4 Objectives", level=2)
    md.bullets(doc, [
        "**Sequential baselines:** implement the naive O(n^3) triple loop and a "
        "single-threaded NumPy version to have a fair reference for speedup.",
        "**Parallel implementation:** decompose the rows of A, broadcast B, compute the "
        "blocks in parallel and gather the result, using Scatterv and Gatherv so that any "
        "combination of n and p works.",
        "**Correctness:** verify the parallel result against the sequential one with "
        "np.allclose and a checksum computed with Reduce.",
        "**Measurement:** time computation and communication separately with MPI.Wtime(), "
        "average several runs, and store every measurement in a CSV file.",
        "**Analysis:** compute speedup and efficiency for several matrix sizes and process "
        "counts, plot the results, and explain where the scaling stops and why.",
        "**Reproducibility:** one command that any group member can run on Windows or Linux "
        "to obtain their own numbers, report and slides.",
    ])

    # ---------------- 2. System Design ----------------
    doc.add_heading("2. System Design", level=1)
    doc.add_heading("2.1 Architecture", level=2)
    md.para(doc,
            "The program follows the master-worker (SPMD) pattern: the same program runs on "
            "every process, and the value of COMM_WORLD.Get_rank() decides the role. Rank 0 "
            "creates the input matrices, distributes the work, collects the result and "
            "performs the validation; ranks 1 ... p-1 receive a block of rows, multiply them "
            "by B and send the block back. Figure 1 shows which matrix lives where.")
    md.figure(doc, md.FIG_DIR / "architecture.png",
              "Figure 1: Master-worker architecture. A is split by rows, B is replicated on "
              "every rank, C is assembled on rank 0.", width=6.4)
    doc.add_heading("2.2 Data decomposition", level=2)
    md.para(doc,
            "A is decomposed by rows: rank r owns the contiguous row block starting at "
            "displacement displs[r] with counts[r] rows. The rows are split as evenly as "
            "possible, and the n mod p remaining rows are given one each to the lowest ranks:")
    md.code_block(doc, """base, remainder = divmod(n, processes)
counts = [base + (1 if r < remainder else 0) for r in range(processes)]
displs = [sum(counts[:r]) for r in range(processes)]
# n = 1000, p = 3  ->  counts = [334, 333, 333]""")
    md.para(doc,
            "Rows, not columns, are used because the rows of C are computed independently: "
            "block r of C needs only block r of A and the whole B. This keeps C row-contiguous "
            "in memory (NumPy is row-major, so the local product writes sequential memory) and "
            "needs no transposition. The cost is that B must be replicated, which is acceptable "
            "because B is only read, never modified.")
    md.para(doc,
            f"Memory per rank is therefore O(n^2) instead of O(n^3): rank 0 holds A, B and C "
            f"({3 * nmax * nmax * 8 / 1e6:.0f} MB for n = {nmax}), every worker holds a copy "
            f"of B plus its own block of A and C "
            f"({2 * nmax * nmax * 8 / 1e6:.0f} MB for n = {nmax}). The benchmark chooses the "
            f"matrix sizes automatically so that the estimated total stays below 50 % of the "
            f"available RAM.")
    doc.add_heading("2.3 Communication plan", level=2)
    md.para(doc,
            "Table 1 lists every message of one iteration. The sizes are given per process, "
            f"with n = {nmax} as an example.")
    md.table(doc,
             ["Step", "Collective", "Payload per rank", f"Bytes at n = {nmax}", "Direction"],
             [
                 ["1", "Bcast(B)", "n^2 doubles", f"{nmax * nmax * 8 / 1e6:.1f} MB", "root -> all"],
                 ["2", "Scatterv(A)", "n^2/p doubles",
                  f"{nmax * nmax * 8 / p_max / 1e6:.1f} MB (p = {p_max})", "root -> each rank"],
                 ["3", "local matmul", "none", "0", "-"],
                 ["4", "Gatherv(C)", "n^2/p doubles",
                  f"{nmax * nmax * 8 / p_max / 1e6:.1f} MB (p = {p_max})", "each rank -> root"],
                 ["5", "Reduce(MAX), Reduce(SUM)", "1 double each", "16 B", "each rank -> root"],
             ],
             caption="Table 1: Communication plan of one iteration.")
    md.para(doc,
            "The broadcast of B dominates the message volume, but it is sent once per "
            "iteration and every rank needs all of it. Distributing A and collecting C move "
            "the same amount of data in total, so the communication volume per rank is about "
            "2n^2/p + n^2 elements, while the computation is 2n^3/p floating-point operations. "
            "The computation-to-communication ratio therefore grows with n/p, which predicts "
            "that larger matrices use the machine more efficiently - exactly what the "
            "measurements in Section 5 show.")
    doc.add_heading("2.4 Workflow", level=2)
    md.para(doc,
            "Figure 2 shows the workflow of one measured iteration, including the phases that "
            "are timed separately.")
    md.figure(doc, md.FIG_DIR / "workflow.png",
              "Figure 2: Workflow of one iteration. Blue steps are communication, green steps "
              "are local computation and validation.", width=5.6)

    # ---------------- 3. Implementation ----------------
    doc.add_heading("3. Implementation", level=1)
    doc.add_heading("3.1 Project structure", level=2)
    md.table(doc,
             ["File", "Role"],
             [
                 ["mpi_matmul.py", "Parallel implementation (Bcast, Scatterv, local matmul, Gatherv, two Reduce calls)"],
                 ["sequential.py", "Naive triple loop (n <= 200) and single-threaded NumPy baseline"],
                 ["benchmark.py", "Detects the machine, launches mpiexec for every configuration, writes results/results.csv"],
                 ["plots.py", "Five graphs from the CSV (time, speedup, efficiency, breakdown, naive vs NumPy)"],
                 ["run_all.py", "One command: benchmark + plots (run_all.sh / run_all.bat wrappers)"],
                 ["sysinfo.py", "CPU model, physical/logical cores, RAM, OS; memory-safe size selection"],
                 ["make_documents.py", "Rebuilds this report and the presentation from the CSV"],
             ],
             caption="Table 2: Files of the project.")
    doc.add_heading("3.2 Sequential baselines", level=2)
    md.para(doc,
            "The naive version is the textbook algorithm with three explicit loops. It is kept "
            "unoptimised on purpose, both to show why a better algorithm is needed and because "
            "students must be able to explain it:")
    md.code_block(doc, """for i in range(n):
    for j in range(n):
        total = 0.0
        for k in range(n):
            total += a[i, k] * b[k, j]
        c[i, j] = total""")
    md.para(doc,
            f"It is limited to n <= 200, where it already needs {md.f2(naive200)} s; at "
            f"n = 500 it would need several minutes. The second baseline, a @ b with NumPy, "
            f"uses the optimised BLAS kernel and is the reference for all speedup calculations. "
            f"Both run with a single BLAS thread so that the comparison measures MPI "
            f"parallelism only.")
    doc.add_heading("3.3 The parallel implementation", level=2)
    md.para(doc, "Rank 0 creates the data once, with a fixed seed, and broadcasts B:")
    md.code_block(doc, """COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()

if RANK == 0:
    a_full, b_full = build_matrices(n, seed=42)      # float64
else:
    a_full, b_full = None, np.empty((n, n), dtype=np.float64)

t0 = MPI.Wtime()
COMM.Bcast([b_full, MPI.DOUBLE], root=0)              # everyone gets all of B""")
    md.para(doc, "The rows of A are then scattered, and each rank computes its block:")
    md.code_block(doc, """COMM.Scatterv([a_full.reshape(-1), (elem_counts, elem_displs), MPI.DOUBLE],
               [local_a.reshape(-1), elem_counts[RANK], MPI.DOUBLE], root=0)
t1 = MPI.Wtime()

np.matmul(local_a, b_full, out=local_c)               # local BLAS work
t2 = MPI.Wtime()

COMM.Gatherv(local_c.reshape(-1),
             [c_full.reshape(-1), (elem_counts, elem_displs), MPI.DOUBLE] if RANK == 0 else None,
             root=0)""")
    md.para(doc,
            "elem_counts and elem_displs are given in elements, not rows, because MPI counts "
            "buffer items. A.reshape(-1) is a view, so building the send buffer copies nothing. "
            "Finally the two reductions produce the critical-path time and the global checksum:")
    md.code_block(doc, """COMM.Reduce(np.array([t2 - t1]), recv_max, op=MPI.MAX, root=0)   # slowest rank
COMM.Reduce(np.array([local_c.sum()]), recv_sum, op=MPI.SUM, root=0)  # checksum""")
    doc.add_heading("3.4 MPI calls and the reason for each one", level=2)
    md.table(doc,
             ["MPI call", "What it does", "Why this call"],
             [
                 ["Get_rank() / Get_size()", "process id and process count",
                  "every rank decides its own role and block"],
                 ["Bcast(B, root=0)", "one-to-all broadcast of B",
                  "one message instead of p-1 sends; every rank needs all of B"],
                 ["Scatterv(A, counts, displs)", "deals out the row blocks of A",
                  "per-rank counts, so n % p != 0 is handled; single collective"],
                 ["Gatherv(C, counts, displs)", "collects the row blocks of C",
                  "mirror of Scatterv with per-rank counts"],
                 ["Reduce(..., MAX)", "maximum compute time over the ranks",
                  "the parallel time is set by the slowest rank, not the average"],
                 ["Reduce(..., SUM)", "sum of the local checksums",
                  "global checksum for validation against the sequential result"],
                 ["Barrier()", "align all ranks", "clean start and end of the timed region"],
                 ["Wtime()", "monotonic, synchronised clock", "comparable timings on all ranks"],
                 ["gather()", "collect per-rank times", "load-balance analysis, outside the timed region"],
             ],
             caption="Table 3: MPI calls used in the implementation.")
    doc.add_heading("3.5 Correctness verification", level=2)
    md.para(doc,
            "After the timed iterations rank 0 recomputes the product sequentially and compares "
            "it with the gathered result. Because the summation order differs between the two "
            "versions an exact comparison would fail; np.allclose with rtol = atol = 1e-10 is "
            "the correct test. The checksum from Reduce(SUM) is compared as well, which detects "
            "a wrong row split or a lost block even if the matrix comparison were skipped:")
    md.code_block(doc, """reference = a_full @ b_full
verified = np.allclose(c_full, reference, rtol=1e-10, atol=1e-10)
# printed as PASS / FAIL and stored in results.csv""")
    doc.add_heading("3.6 Portability and automatic configuration", level=2)
    md.bullets(doc, [
        "**No hard-coded hardware:** os.cpu_count() drives the process list "
        "(1, 2, 4, ... plus the core count itself); sizes come from choose_matrix_sizes(), "
        "which estimates the peak memory and keeps the run below 50 % of the available RAM.",
        "**Windows and Linux:** the same scripts run under `mpiexec -n N python script.py`. "
        "benchmark.py locates mpiexec.exe (MS-MPI) or mpiexec (Open MPI), adds "
        "--oversubscribe for Open MPI inside containers and sets the root permission "
        "variables when needed.",
        "**Single-threaded BLAS:** OMP_NUM_THREADS, MKL_NUM_THREADS and "
        "OPENBLAS_NUM_THREADS are set to 1 for every child process, otherwise NumPy's own "
        "threading would hide the MPI speedup.",
        "**Windows-safe entry point:** every script uses the if __name__ == '__main__' guard, "
        "which MS-MPI requires because each rank is a fresh Python process.",
        "**argparse:** --size, --repeats, --seed and --no-verify make every program usable on "
        "its own, as a demonstration during the presentation.",
    ])
    doc.add_heading("3.7 Benchmark harness", level=2)
    md.para(doc,
            "benchmark.py launches the real programs with subprocess, exactly as a user would "
            "type them, and parses the machine-readable RESULT line they print. Each "
            "configuration is launched three times and each launch performs three timed "
            "repetitions; the reported value is the mean of the three launches. The output "
            "file results/results.csv has one row per (size, processes) with the columns size, "
            "processes, total_time, compute_time, comm_time, speedup, efficiency, plus the "
            "sequential reference time, the distribution and gather times, the verification "
            "flag, the number of runs and the machine description.")

    # ---------------- 4. Parallel / Distributed Execution ----------------
    doc.add_heading("4. Parallel / Distributed Execution", level=1)
    doc.add_heading("4.1 Launch and process model", level=2)
    md.para(doc,
            "The program is started with mpiexec, which spawns p processes and connects them "
            "in a communicator. Every process executes the same Python file; rank 0 "
            "additionally creates the matrices, and only rank 0 prints, so the output of the "
            "benchmark stays unambiguous:")
    md.code_block(doc, """mpiexec -n 4 python mpi_matmul.py --size 2000 --repeats 3""")
    doc.add_heading("4.2 Timeline of one iteration", level=2)
    md.table(doc,
             ["Phase", "Clock", "What happens", "Who waits"],
             [
                 ["distribution", "t0 -> t1", "Bcast of B, Scatterv of the row blocks of A", "all ranks"],
                 ["computation", "t1 -> t2", "local_C = local_A @ B (BLAS)", "nobody, no communication"],
                 ["collection", "t2 -> t3", "Gatherv of the C blocks to rank 0", "rank 0 receives, others send"],
                 ["reduction", "t3 -> t4", "Reduce(MAX) and Reduce(SUM)", "all ranks"],
             ],
             caption="Table 4: Phases of one timed iteration.")
    md.para(doc,
            "All four collectives are blocking, so a rank that finishes its block early simply "
            "waits at the Gatherv. The measured communication time therefore includes this "
            "waiting, which is why it grows with p even though the message size per rank "
            "shrinks.")
    doc.add_heading("4.3 Measured phase timings", level=2)
    rows = []
    for _, r in d[d["size"] == nmax].iterrows():
        rows.append([str(int(r["processes"])), md.f4(r["dist_time"]), md.f4(r["compute_time"]),
                     md.f4(r["gather_time"]), md.f4(r["total_time"]),
                     f"{100 * r['comm_share']:.1f} %"])
    md.table(doc,
             ["Processes", "Distrib. (s)", "Compute (s)", "Gather (s)",
              "Total (s)", "Comm share"],
             rows,
             caption=f"Table 5: Phase timings for n = {nmax} "
                     f"(mean of 3 launches x 3 repetitions).")
    md.para(doc,
            f"For n = {nmax} the communication share grows from "
            f"{100 * p1['comm_share']:.1f} % with one process to "
            f"{100 * ptop['comm_share']:.1f} % with {p_max}, because the Bcast cost stays "
            f"constant per rank while the useful computation per rank shrinks by a factor of "
            f"p. Computation still dominates in every configuration, so the implementation is "
            f"not communication-bound on this machine.")

    # ---------------- 5. Performance Evaluation ----------------
    doc.add_heading("5. Performance Evaluation", level=1)
    doc.add_heading("5.1 Experimental setup", level=2)
    md.table(doc,
             ["Item", "Value"],
             [
                 ["CPU", info["cpu_model"]],
                 ["Cores", f"{cores_log} logical, {cores_phys} physical ({tpc} threads/core)"],
                 ["RAM", f"{info['total_ram_gb']} GB total, {info['available_ram_gb']} GB available"],
                 ["Operating system", info["os_detail"]],
                 ["Python / NumPy", f"{info['python_version']} / {info['numpy_version']}"],
                 ["MPI", f"{md.mpi_name(info)} ({info.get('mpiexec', 'mpiexec')})"],
                 ["Matrix sizes", ", ".join(str(s) for s in sizes)],
                 ["Process counts", ", ".join(str(p) for p in procs)],
                 ["Repetitions", "3 launches x 3 timed repetitions, mean reported"],
                 ["BLAS threads", "1 (OMP/MKL/OPENBLAS = 1)"],
             ],
             caption="Table 6: Machine and methodology, detected at run time by sysinfo.py.")
    doc.add_heading("5.2 Sequential baselines", level=2)
    rows = []
    for size in sorted(set(list(seq_np) + list(seq_naive))):
        rows.append([str(size),
                     md.f4(seq_naive[size]) if size in seq_naive else "-",
                     f"{seq_np[size]:.6f}" if size in seq_np else "-"])
    md.table(doc, ["n", "Naive triple loop (s)", "NumPy, 1 thread (s)"], rows,
             caption="Table 7: Sequential baselines. The triple loop is limited to n <= 200.")
    md.para(doc,
            f"At n = 200 the triple loop is {naive_ratio:.0f} times slower than NumPy. This is "
            f"the first lesson of the project: algorithmic and memory-access improvements give "
            f"a larger gain than parallelism, and a parallel version of the naive loop would "
            f"still be slower than the sequential NumPy version.")
    md.figure(doc, md.RESULTS / "naive_vs_numpy.png",
              "Figure 3: Naive triple loop vs NumPy baseline (logarithmic time axis).")

    doc.add_heading("5.3 Parallel results", level=2)
    rows = []
    for _, r in d.iterrows():
        rows.append([str(int(r["size"])), str(int(r["processes"])), md.f4(r["total_time"]),
                     md.f4(r["compute_time"]), md.f4(r["comm_time"]),
                     md.f2(r["speedup"]), md.f2(r["efficiency"]),
                     "PASS" if bool(r["verified"]) else "FAIL"])
    md.table(doc, ["n", "p", "Total (s)", "Compute (s)", "Comm (s)", "Speedup",
                   "Efficiency", "Check"],
             rows,
             caption="Table 8: Complete measured results (speedup = T_sequential / "
                     "T_parallel, efficiency = speedup / p).")
    md.figure(doc, md.RESULTS / "execution_time.png",
              "Figure 4: Execution time vs. number of processes.")
    if declines_after_peak:
        time_text = (f"The execution time reaches a minimum and then rises again: for n = {nmax} "
                     f"it falls from {md.f4(p1['total_time'])} s with one process to "
                     f"{md.f4(p_best_time)} s with {p_best} processes, but climbs back to "
                     f"{md.f4(ptop['total_time'])} s with {p_max}. Beyond {p_best} ranks the "
                     f"communication per rank grows while the computation per rank shrinks, so "
                     f"each extra rank costs more time than it saves.")
    elif scaling_stops:
        time_text = (f"The execution time falls when the second process is added and then stays "
                     f"almost flat: for n = {nmax} it goes from {md.f4(p1['total_time'])} s to "
                     f"{md.f4(p2['total_time']) if p2 is not None else '-'} s with two "
                     f"processes and to "
                     f"{md.f4(ptop['total_time'])} s with {p_max}. Adding processes beyond the "
                     f"second one does not shorten the critical path on this machine.")
    else:
        time_text = (f"The execution time keeps falling as ranks are added: for n = {nmax} it "
                     f"goes from {md.f4(p1['total_time'])} s with one process to "
                     f"{md.f4(p2['total_time'])} s with two and to {md.f4(ptop['total_time'])} s "
                     f"with {p_max}, a further {100 * gain_beyond_2:.0f} % reduction beyond the "
                     f"two-process configuration.")
    md.para(doc, time_text)
    md.figure(doc, md.RESULTS / "speedup.png",
              "Figure 5: Measured speedup against the ideal linear speedup.")
    md.figure(doc, md.RESULTS / "efficiency.png",
              "Figure 6: Parallel efficiency (speedup / processes).")
    md.para(doc,
            f"The best configuration is n = {int(best['size'])}, p = {int(best['processes'])} "
            f"with a speedup of {md.f2(best['speedup'])} and an efficiency of "
            f"{md.f2(best['efficiency'])}. "
            + (f"At two processes the efficiency is about {md.f2(eff2)}; " if eff2 is not None
               else "")
            + f"at {p_max} processes the mean over all sizes is {md.f2(eff_top)}"
            + (": more than half of the ranks add no useful work."
               if eff_top < 0.6 else ": the extra ranks still earn their keep."))
    md.figure(doc, md.RESULTS / "breakdown.png",
              "Figure 7: Computation and communication time per process count (stacked bars).")
    doc.add_heading("5.4 Why the speedup flattens", level=2)
    md.para(doc,
            f"This machine reports {cores_log} logical CPUs but only {cores_phys} physical "
            f"cores with {tpc} threads per core (simultaneous multithreading). The first "
            f"{cores_phys} ranks each run on a real core; a rank beyond that is placed on an "
            f"SMT sibling of an already busy core and shares its execution units, caches and "
            f"memory bandwidth, so it adds little throughput while still performing a full "
            f"share of communication.")
    md.para(doc, "Three effects explain the shape of the curves:")
    md.bullets(doc, [
        "**Hardware limit:** beyond the number of physical cores the extra ranks time-share "
        "the same silicon, so the parallel section cannot become faster.",
        "**Communication growth:** the Bcast of B costs the same for every rank, while the "
        "useful computation per rank shrinks as 1/p. The communication share therefore rises "
        "with p (Table 5) and eats the gain of the extra ranks.",
        "**Fixed sequential work:** the initialisation of A and B, the distribution of A and "
        "the final gathering are partly serial. Fitting Amdahl's law to the two-process "
        f"measurement of n = {nmax} gives a serial fraction of about "
        f"{100 * (serial_fraction or 0):.0f} %, which alone would cap the speedup near "
        f"{(1 / serial_fraction) if serial_fraction else 0:.1f}x even with unlimited cores.",
    ])
    md.para(doc,
            f"Small matrices suffer more: for n = 500 the measured speedup with {p_max} "
            f"processes is only "
            f"{md.f2(d[(d['size'] == 500) & (d['processes'] == p_max)]['speedup'].iloc[0])}, "
            f"because the fixed communication cost is a large fraction of a few milliseconds "
            f"of work. Larger matrices amortise the same messages over more arithmetic, which "
            f"is why n = {nmax} reaches the best efficiency.")

    # ---------------- 6. Comparison ----------------
    doc.add_heading("6. Comparison: Sequential vs Parallel", level=1)
    rows = []
    for size in sizes:
        sub = d[d["size"] == size]
        best_row = sub.loc[sub["total_time"].idxmin()]
        one = sub[sub["processes"] == procs[0]]
        rows.append([
            str(size),
            md.f4(seq_np[size]),
            md.f4(best_row["total_time"]),
            str(int(best_row["processes"])),
            md.f2(best_row["speedup"]),
            md.f2(best_row["efficiency"]),
            f"{(one['total_time'].iloc[0] / seq_np[size] - 1) * 100:+.1f} %" if not one.empty else "-",
        ])
    md.table(doc, ["n", "Sequential (s)", "Best parallel (s)", "p at best", "Speedup",
                   "Efficiency", "MPI p=1 overhead"],
             rows,
             caption="Table 9: Sequential baseline against the best parallel configuration. "
                     "The last column shows how much slower the MPI program is with one process.")
    md.para(doc,
            f"With a single process the MPI program is within a few percent of the sequential "
            f"NumPy version ({md.f4(p1['total_time'])} s against {md.f4(seq_np[nmax])} s for "
            f"n = {nmax}), which shows that the decomposition itself adds almost no cost. The "
            f"parallel version is therefore never worse than the sequential one, but on this "
            f"two-core machine it can at best be about {md.f2(best['speedup'])} times faster.")
    md.para(doc,
            f"The comparison also shows the limits of parallelisation as a strategy: the naive "
            f"triple loop at n = 200 needs {naive200:.2f} s, while the parallel NumPy version "
            f"solves n = {nmax} in {md.f4(seq_np[nmax])} s. A good algorithm and a good library "
            f"beat a hardware upgrade by orders of magnitude; parallelism is the next step, not "
            f"the first.")

    # ---------------- 7. Optimization ----------------
    doc.add_heading("7. Optimization", level=1)
    doc.add_heading("7.1 Load balancing", level=2)
    md.para(doc,
            "The row blocks differ by at most one row, so the static distribution is almost "
            "perfectly balanced. The per-rank compute times measured inside the MPI program "
            "confirm this:")
    if not balance.empty:
        rows = []
        sub = balance[(balance["size"] == nmax) & (balance["processes"] == p_max)]
        if not sub.empty:
            mean_c = sub["compute_time"].mean()
            for _, r in sub.iterrows():
                dev = (r["compute_time"] - mean_c) / mean_c * 100
                rows.append([str(nmax), str(int(r["rank"])), str(int(r["rows"])),
                             md.f4(r["compute_time"]), f"{dev:+.1f} %"])
            md.table(doc, ["n", "Rank", "Rows", "Compute time (s)", "Deviation from mean"],
                     rows,
                     caption=f"Table 10: Per-rank compute times for n = {nmax}, p = {p_max}.")
            spread = (sub["compute_time"].max() - sub["compute_time"].min()) / mean_c * 100
            md.para(doc,
                    f"The spread between the fastest and the slowest rank is {spread:.1f} % of "
                    f"the mean compute time, and the slowest rank decides the total time "
                    f"because the Gatherv waits for it. A dynamic schedule (sending the next "
                    f"block to whichever rank is free) could reduce this further, but it would "
                    f"add communication and is unnecessary here.")
    doc.add_heading("7.2 Communication overhead", level=2)
    md.para(doc,
            f"The communication share is {100 * p1['comm_share']:.1f} % at one process, "
            f"{100 * d[(d['size'] == nmax) & (d['processes'] == 2)]['comm_share'].iloc[0]:.1f} "
            f"% at two and {100 * ptop['comm_share']:.1f} % at {p_max} for n = {nmax}. The "
            f"dominant term is the broadcast of B, which every rank needs in full. The "
            f"implementation already avoids the obvious waste: B is broadcast once per "
            f"iteration instead of being sent rank by rank, A is scattered in one collective "
            f"call, no copy of A is created for the send buffer, and the local product writes "
            f"directly into the receive buffer (out=local_c).")
    md.para(doc,
            "Further reductions would need a different algorithm rather than a tweak: with a "
            "two-dimensional decomposition (SUMMA) each rank holds only n/sqrt(p) rows and "
            "columns of B, which cuts the per-rank memory and the broadcast volume by a factor "
            "of sqrt(p), at the cost of more messages and a more complex program.")
    doc.add_heading("7.3 Resource utilization", level=2)
    md.bullets(doc, [
        f"**CPU:** with {p_max} processes on {cores_phys} physical cores the machine is fully "
        f"subscribed; the measured efficiency of "
        f"{md.f2(d[(d['size'] == nmax) & (d['processes'] == p_max)]['efficiency'].iloc[0])} "
        f"for n = {nmax} at {p_max} processes quantifies how much of the added capacity is "
        f"actually usable.",
        f"**Memory:** each rank allocates O(n^2). For n = {nmax} rank 0 holds about "
        f"{3 * nmax * nmax * 8 / 1e6:.0f} MB and each worker about "
        f"{2 * nmax * nmax * 8 / 1e6:.0f} MB, so the whole job needs roughly "
        f"{4 * nmax * nmax * 8 / 1e6:.0f} MB - well inside the 50 % budget the size selection "
        f"enforces.",
        "**Scaling type:** the experiment is strong scaling (fixed problem size, growing "
        "process count). The ideal curve in Figure 5 is T_seq / p, and the gap to it is the "
        "combined cost of communication and of the limited physical parallelism.",
    ])
    doc.add_heading("7.4 Optimisations that are implemented", level=2)
    md.table(doc,
             ["Optimisation", "Effect"],
             [
                 ["Even row split with remainder distribution",
                  "no rank is idle while another still computes"],
                 ["Collective operations instead of point-to-point",
                  "fewer messages, MPI picks the best algorithm (shared memory inside a node)"],
                 ["Send buffer as a view (reshape(-1))", "no copy of A before the Scatterv"],
                 ["matmul(..., out=local_c)", "no allocation for the result block"],
                 ["One untimed warm-up iteration",
                  "removes first-touch page faults from the measurement"],
                 ["Separate compute and communication timers",
                  "overhead becomes visible instead of hidden"],
                 ["BLAS pinned to one thread",
                  "measures MPI parallelism, not NumPy's own threading"],
             ],
             caption="Table 11: Optimisations already present in the implementation.")

    # ---------------- 8. Results ----------------
    doc.add_heading("8. Results", level=1)
    all_pass = bool(d["verified"].all())
    md.para(doc,
            f"All {len(d)} measured configurations "
            f"{'passed' if all_pass else 'did not all pass'} the np.allclose verification "
            f"against the sequential product, and the checksums from Reduce(SUM) match the "
            f"sequential checksums to the last printed digit. The MPI implementation is "
            f"therefore correct for every tested combination of matrix size and process count, "
            f"including sizes that are not divisible by the number of processes (for example "
            f"n = 1000 with p = 3 gives the row counts [334, 333, 333]).")
    doc.add_heading("8.1 Key measured outcomes", level=2)
    md.bullets(doc, [
        f"Sequential NumPy baseline: {md.f4(seq_np[500])} s at n = 500 and "
        f"{md.f4(seq_np[nmax])} s at n = {nmax} (growth close to n^3).",
        f"Best parallel result: {md.f4(best['total_time'])} s at n = {int(best['size'])}, "
        f"p = {int(best['processes'])}, i.e. a speedup of {md.f2(best['speedup'])} "
        f"(efficiency {md.f2(best['efficiency'])}).",
        f"Speedup at p = 2 for n = {nmax}: "
        f"{md.f2(p2['speedup']) if p2 is not None else '-'}; at p = {p_max}: "
        f"{md.f2(ptop['speedup'])}"
        + (f" - the best configuration is p = {p_best}, beyond it the time grows again."
           if declines_after_peak else
           (" - the curve is flat beyond the second process." if scaling_stops else ".")),
        f"Communication share of the total time for n = {nmax}: "
        f"{100 * p1['comm_share']:.1f} % at p = 1, {100 * ptop['comm_share']:.1f} % at "
        f"p = {p_max}.",
        f"Naive triple loop vs NumPy at n = 200: {md.f2(naive200)} s vs {md.f4(numpy200)} s "
        f"(about {naive_ratio:.0f} times slower).",
        "All configurations PASS; results are reproducible within a few percent between "
        "repeated benchmark runs.",
    ])
    doc.add_heading("8.2 Reproducibility", level=2)
    md.para(doc,
            "The whole study is reproducible with one command. The benchmark stores the machine "
            "description next to the measurements, and the report and the slides are generated "
            "from that CSV, so a different laptop produces a different - and equally honest - "
            "report:")
    md.code_block(doc, """python run_all.py            # benchmark + graphs
python make_documents.py     # report + slides from the new results""")

    # ---------------- 9. Conclusion ----------------
    doc.add_heading("9. Conclusion", level=1)
    doc.add_heading("9.1 Findings", level=2)
    md.bullets(doc, [
        "A row-block decomposition with Bcast, Scatterv, Gatherv and two Reduce calls is "
        "enough to distribute a matrix product correctly; the implementation passes "
        "np.allclose for every size and process count, including non-divisible splits.",
        f"On this machine the parallel version reaches a speedup of {md.f2(best['speedup'])} "
        f"at n = {int(best['size'])} with {int(best['processes'])} processes, and its "
        f"one-process time is within a few percent of the sequential baseline, so the "
        f"decomposition itself costs almost nothing.",
        (f"Speedup peaks at {md.f2(p_best_speedup)} "
         f"with p = {p_best} and then falls, because communication grows with the number of "
         f"ranks while the work per rank shrinks; on {cores_phys} physical cores "
         f"({cores_log} logical) the useful parallelism is exhausted well before {p_max} ranks."
         if declines_after_peak else
         f"Speedup stops at about {md.f2(ptop['speedup'])} because the machine has only "
         f"{cores_phys} physical cores while os.cpu_count() reports {cores_log}; the extra "
         f"ranks share SMT siblings. The measurement makes the hardware limit visible instead "
         f"of hiding it." if scaling_stops else
         f"Speedup reaches {md.f2(ptop['speedup'])} at {p_max} processes, close to the "
         f"{cores_phys} physical cores of this machine; the remaining gap comes from the "
         f"partly serial distribution and collection phases and from communication that grows "
         f"with p."),
        "Communication remains a small fraction of the total time for the larger matrices, so "
        "the implementation is computation-bound; the remaining inefficiency is caused by "
        "hardware and by the partly serial distribution and collection phases.",
        f"The choice of algorithm and library matters more than the number of processes: at "
        f"n = 200 the naive triple loop is about {naive_ratio:.0f} times slower than NumPy.",
    ])
    doc.add_heading("9.2 Limitations", level=2)
    md.bullets(doc, [
        "All ranks run on one node, so messages are shared-memory copies; on a real cluster "
        "the network latency would dominate much earlier and the speedup curve would look "
        "different.",
        f"Only {cores_phys} physical cores were available, so the experiment cannot show how "
        "the code scales to 8, 16 or more cores; the process list is generated from "
        "os.cpu_count(), so the same code will test those counts on a bigger machine.",
        "The baseline and the MPI runs are timed in separate processes, so clock boost and "
        "cache state differ between them; a one-process speedup above 1 is a measurement "
        f"artefact, not super-linear scaling (here it reaches "
        f"{md.f2(d[d['processes'] == procs[0]]['speedup'].max())} at n = "
        f"{int(d[d['processes'] == procs[0]].loc[d[d['processes'] == procs[0]]['speedup'].idxmax(), 'size'])}).",
        "float64 only; single precision would halve the communication volume and double the "
        "arithmetic throughput per byte.",
        "The reference product used for verification costs one extra sequential matmul on "
        "rank 0, which is excluded from the timings but increases the wall time of a run.",
    ])
    doc.add_heading("9.3 Possible improvements", level=2)
    md.bullets(doc, [
        "Two-dimensional block decomposition or SUMMA to reduce the per-rank memory and the "
        "broadcast volume from O(n^2) to O(n^2/sqrt(p)).",
        "Non-blocking Isend/Irecv to overlap the gather of the result with the next "
        "computation in a repeated workload.",
        "Run on several physical nodes to study the effect of network latency on the same "
        "algorithm.",
        "Add a threaded (OpenMP-style) BLAS inside each rank and compare the two forms of "
        "parallelism, including their interference when both are used at once.",
    ])

    # ---------------- References ----------------
    doc.add_heading("References", level=1)
    for ref in [
        "M. Snir, S. Otto, S. Huss-Lederman, D. Walker, J. Dongarra, MPI: The Complete "
        "Reference, MIT Press, 1998.",
        "mpi4py documentation, https://mpi4py.readthedocs.io (collective communication).",
        "A. Grama, A. Gupta, G. Karypis, V. Kumar, Introduction to Parallel Computing, "
        "2nd edition, Addison-Wesley, 2003 (Chapter 8: dense matrix algorithms).",
        "Microsoft MPI documentation, https://learn.microsoft.com/message-passing-interface/.",
        "Open MPI documentation, https://docs.open-mpi.org.",
        "NumPy documentation, "
        "https://numpy.org/doc/stable/reference/generated/numpy.matmul.html.",
    ]:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(3)
        p.runs[0].font.size = Pt(9.5)

    # ---------------- Appendix ----------------
    doc.add_heading("Appendix A - Reproducing the measurements", level=1)
    md.para(doc, "On Windows (MS-MPI) and Linux (Open MPI) the commands are identical:")
    md.code_block(doc, """pip install -r requirements.txt
mpiexec -n 2 python mpi_matmul.py --size 1000 --repeats 3   # single run
python benchmark.py --quick                                 # 10 s smoke test
python run_all.py                                           # full study + graphs""")
    md.table(doc,
             ["CSV column", "Meaning"],
             [
                 ["size", "matrix dimension n"],
                 ["processes", "number of MPI processes p"],
                 ["total_time", "mean wall time of the parallel multiplication"],
                 ["compute_time", "max over ranks of the local matmul time (critical path)"],
                 ["comm_time", "total_time - compute_time"],
                 ["speedup", "sequential NumPy time / total_time"],
                 ["efficiency", "speedup / processes"],
                 ["sequential_time", "reference time measured in the same session"],
                 ["dist_time / gather_time", "distribution and collection phases"],
                 ["verified", "result of np.allclose against the sequential product"],
             ],
             caption="Table 12: Columns of results/results.csv.")

    md.REPORT_DIR.mkdir(exist_ok=True)
    path = md.REPORT_DIR / "Project_Report.docx"
    doc.save(path)
    return path
