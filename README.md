# Distributed Matrix Multiplication using MPI

**Course:** CS-424 Parallel and Distributed Computing
**Topic:** Parallel matrix multiplication with MPI (message passing) in Python
**Stack:** Python 3, `mpi4py`, NumPy, pandas, matplotlib

A row-block parallel matrix multiplication `C = A @ B` written with `mpi4py`, together
with a sequential baseline, an automatic benchmark driver, plots, a full report and a
presentation. Everything is portable: the same code runs on **Windows with MS-MPI** and
on **Linux/macOS with Open MPI**.

> **New here?** Follow **[FIRST_RUN.md](FIRST_RUN.md)** — a step-by-step Windows
> walkthrough from installing MS-MPI to reading your first graph.

---

## 1. What is in this repository

| File | Purpose |
|---|---|
| `mpi_matmul.py` | Parallel implementation: `Bcast` + `Scatterv` + local matmul + `Gatherv` + two `Reduce` calls. Times computation and communication separately and verifies the result. |
| `sequential.py` | Two baselines: the naive O(n³) triple loop (small matrices, ≤ 200) and the single-threaded NumPy matmul. |
| `benchmark.py` | Driver: detects the machine, chooses sizes and process counts, launches `mpiexec` for every configuration, averages 3 runs, writes `results/results.csv`. |
| `plots.py` | Turns the CSV into 5 PNG graphs in `results/`. |
| `run_all.py` | One command that runs the benchmark **and** the plots. |
| `run_all.sh` / `run_all.bat` | Convenience wrappers for Linux/macOS and Windows. |
| `FIRST_RUN.md` | Windows step-by-step: MS-MPI install, venv, first run, error messages. |
| `.vscode/tasks.json` | Ready-made VS Code tasks (Ctrl+Shift+B) for the benchmark, a single MPI run, the plots and the documents. |
| `sysinfo.py` | Auto-detects CPU model, physical/logical cores, RAM, OS; picks safe matrix sizes and the process list. |
| `make_documents.py` | Rebuilds `report/Project_Report.docx` and `slides/Presentation.pptx` from the measured CSV (helpers, diagrams, entry point). |
| `report_builder.py` / `slides_builder.py` | The actual Word / PowerPoint builders used by `make_documents.py`. |
| `results/` | `results.csv`, `sequential.csv`, `load_balance.csv`, `machine_info.json`, the 5 graphs. |
| `report/` | `Project_Report.docx` (+ architecture and workflow diagrams). |
| `slides/` | `Presentation.pptx`. |

No hardware value is hard-coded anywhere: the number of processes, the matrix sizes and
the machine description are all detected at run time.

---

## 2. Setup

### Windows (Microsoft MPI)

A step-by-step Windows walkthrough, including the first run and the usual error
messages, is in **[FIRST_RUN.md](FIRST_RUN.md)**.

1. Install the **MS-MPI runtime** (`msmpisetup.exe`) from
   <https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi>.
   It provides `mpiexec.exe` and `msmpi.dll`, which the prebuilt mpi4py wheels link
   against, so the runtime is required and sufficient for a normal install.
2. Install the **MS-MPI SDK** (`msmpisdk.msi`, same page) as well if you can. It is only
   needed when pip has to compile mpi4py from source (no wheel for your Python version),
   but it costs little and removes a failure mode.
3. Close and reopen the terminal so `mpiexec.exe` is on `PATH`
   (usually `C:\Program Files\Microsoft MPI\Bin`).
4. Create a virtual environment and install the Python packages:

   ```bat
   py -m venv .venv
   .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Check the installation. You must see **two** lines, `rank 0 of 2` and `rank 1 of 2`:

   ```bat
   mpiexec -n 2 python -c "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.Get_rank(), 'of', MPI.COMM_WORLD.Get_size())"
   ```

> `ImportError: DLL load failed ... msmpi.dll` means Windows cannot find the runtime DLL.
> Set `MSMPI_BIN` once with `setx MSMPI_BIN "C:\Program Files\Microsoft MPI\Bin"` and
> reopen the terminal.
>
> If `pip install mpi4py` starts compiling and fails, your Python version has no wheel:
> install the **SDK** or use Python 3.10-3.12.

### Linux (Open MPI)

```bash
sudo apt update
sudo apt install -y openmpi-bin libopenmpi-dev   # Debian/Ubuntu
# Fedora: sudo dnf install openmpi openmpi-devel
# macOS : brew install open-mpi

python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Check:

```bash
mpiexec -n 2 python -c "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.Get_rank())"
```

Notes:
* Inside a container or on a shared VM Open MPI may report fewer "slots" than
  `os.cpu_count()`. `benchmark.py` adds `--oversubscribe` automatically in that case.
* Open MPI refuses to run as `root` unless `OMPI_ALLOW_RUN_AS_ROOT=1` and
  `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` are set; the benchmark sets them automatically.

---

## 3. How to run

Everything (benchmark + graphs) with one command:

```bash
python run_all.py          # Windows and Linux
./run_all.sh               # Linux/macOS shortcut
run_all.bat                # Windows shortcut
```

Useful options:

```bash
python run_all.py --quick                 # ~10 s smoke test (n = 300, 500; p = 1, 2)
python run_all.py --sizes 500 1000 --processes 1 2 4 --runs 5 --repeats 3
```

Individual programs:

```bash
# sequential baselines
python sequential.py --size 1000 --repeats 3
python sequential.py --size 200  --repeats 1 --naive      # triple loop, n <= 200

# parallel version, launched exactly like any MPI program
mpiexec -n 4 python mpi_matmul.py --size 1000 --repeats 3
mpiexec -n 3 python mpi_matmul.py --size 1000             # n % p != 0 is handled

# graphs only
python plots.py
```

`mpi_matmul.py` prints a readable line and a machine-readable one:

```
size=1000 processes=4 total=0.025170s compute=0.020713s comm=0.004457s rows=[250, 250, 250, 250] checksum=-9197.770461 -> PASS
RESULT {"size": 1000, "processes": 4, ...}
```

### 3.1 Which editor / IDE?

Use **VS Code** (or PyCharm) to *edit*, and the **integrated terminal** to *run*. No IDE
button can start an MPI job correctly: pressing Run/F5 on `mpi_matmul.py` starts one
Python process, `COMM_WORLD.Get_size()` returns 1, and the "parallel" run is silently
sequential. The launcher must be `mpiexec`.

**VS Code**

1. Install the Microsoft **Python** extension and open this folder.
2. `Ctrl+Shift+P` → *Python: Select Interpreter* → pick your `.venv`.
3. `Ctrl+Shift+B` runs the default task (`run_all.py`). *Terminal → Run Task* lists the others:

   | Task | What it does |
   |---|---|
   | `run_all.py - full benchmark + plots` | the whole study (~1 min) |
   | `run_all.py --quick - 10 s smoke test` | n = 300, 500 with p = 1, 2 |
   | `mpi_matmul.py - choose size and process count` | asks for `n` and for `-n`, then runs `mpiexec` |
   | `sequential.py - one baseline size` | one baseline measurement |
   | `plots.py - redraw the graphs only` | rebuilds the five PNGs |
   | `make_documents.py - rebuild report + slides` | rebuilds the Word and PowerPoint files |

   On Linux/macOS the MPI task adds `--oversubscribe` automatically (see the slots note
   below); on Windows the plain `mpiexec -n N python mpi_matmul.py ...` is used.

**PyCharm** — fine for editing; run from the built-in *Terminal* tab, or create a shell
script run configuration containing
`mpiexec -n 4 python mpi_matmul.py --size 2000 --repeats 3`.

**Avoid** Spyder, Jupyter and IDLE for running this code: they execute inside a
long-lived IPython kernel, `mpiexec` cannot start a kernel-based script, and `mpi4py`
tends to hang on a second run in the same kernel. They are fine for poking at
`results/results.csv` in a scratch notebook.

If `mpiexec -n 4 python mpi_matmul.py ...` reports *"not enough slots available"* on
Linux, the launcher sees fewer slots than `os.cpu_count()`; add `--oversubscribe`
(`mpiexec --oversubscribe -n 4 ...`). `benchmark.py` already does this for you, and
MS-MPI has no slot check at all.

---

## 4. Design

### 4.1 Data decomposition (row block)

A is split by **rows**; every process keeps the **whole** B. For `p` processes and `n`
rows:

```
rows per rank  = n // p,  the first (n % p) ranks get one extra row
```

For `n = 1000, p = 3` the blocks are `[334, 333, 333]`. The uneven split is why the
vector collectives (`Scatterv` / `Gatherv`) are used instead of `Scatter` / `Gather`.

```
            A (n x n)                 B (n x n)              C (n x n)
        +----------------+        +----------------+      +----------------+
 rank 0 | rows 0   .. 249|        |                |      | rows 0   .. 249|
 rank 1 | rows 250 .. 499|  @     |   full copy    |  =   | rows 250 .. 499|
 rank 2 | rows 500 .. 749|        |   on every     |      | rows 500 .. 749|
 rank 3 | rows 750 .. 999|        |   rank         |      | rows 750 .. 999|
        +----------------+        +----------------+      +----------------+
```

Each rank needs all of B because row `i` of C is `A[i, :] · B` — a full row of A times
the whole matrix B. Sending the whole B once per rank with a broadcast is cheaper than
any scheme that would ship parts of B around during the computation.

### 4.2 MPI calls and why each one is used

| Call | Where | Why |
|---|---|---|
| `COMM_WORLD.Get_rank()/Get_size()` | start | Identify the process and the number of processes. |
| `COMM.Bcast([B, MPI.DOUBLE], root=0)` | distribution | One-to-all broadcast: rank 0 sends B to everybody in a single collective, instead of `p-1` separate `Send`/`Recv` pairs. |
| `COMM.Scatterv(...)` | distribution | Splits A by rows with **per-rank counts and displacements**, so any `n`/`p` combination works. It is a single collective, and it lets MPI choose the best transport (shared memory inside one node). |
| `np.matmul(local_A, B, out=local_C)` | computation | Local BLAS work, no communication. |
| `COMM.Gatherv(...)` | collection | Mirror of `Scatterv`: collects the row blocks back on rank 0 with per-rank counts. |
| `COMM.Reduce(..., op=MPI.MAX, root=0)` | after compute | Root learns the **slowest** rank's compute time — the critical path of the run. |
| `COMM.Reduce(..., op=MPI.SUM, root=0)` | after compute | Sums the per-rank checksums into one global checksum for validation. |
| `COMM.Barrier()` | start / end | Aligns all ranks before and after the timed region. |
| `MPI.Wtime()` | timing | Monotonic wall clock that is synchronised across ranks, so timings from different ranks are comparable. |
| `COMM.gather(...)` | diagnostics | Collects per-rank compute times (outside the timed region) to analyse load balance. |

### 4.3 Timing model

```
t0  Bcast(B) + Scatterv(A)          -> distribution time
t1  local matmul                    -> computation time  (max over ranks via MPI.MAX)
t2  Gatherv(C) + Reduce(MAX) + Reduce(SUM) -> collection time
```

* `total_time = t4 - t0` (everything the parallel program spends on the multiplication)
* `compute_time = max over ranks of (t2 - t1)` — the critical path, not the average
* `comm_time = total_time - compute_time` — distribution, collection, reductions and any
  waiting at synchronisation points

One untimed warm-up iteration runs before the measured repetitions, and the sequential
baseline warms up too, so both sides are measured on warm caches and allocated pages.

### 4.4 Correctness check

Rank 0 computes the reference product with the same NumPy build and compares:

```python
np.allclose(C_mpi, A @ B, rtol=1e-10, atol=1e-10)     # prints PASS / FAIL
```

In addition the global checksum from `Reduce(SUM)` is compared with the checksum of the
sequential result. Floating-point summation order differs between the two versions, which
is exactly why `allclose` (and not `==`) is the right test.

### 4.5 Reproducible measurements

`benchmark.py` sets `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1` for
every child process. Without this, NumPy's own BLAS threading would already use all cores
inside a single rank and the MPI speedup would look far worse than it is. Every
configuration is launched 3 times, with 3 timed repetitions per launch, and the mean is
reported.

---

## 5. Results (measured on this machine)

Machine detected automatically by `sysinfo.py`: **AMD Ryzen 5 7430U**, 12 logical CPUs,
**6 physical cores** (2 threads/core), 7.41 GB RAM, **Windows 11**, Python 3.15.2,
NumPy 2.5.5, **MS-MPI** launched through `mpiexec`.

Matrix sizes were chosen automatically as 500, 1000, 1500 and 2000 (the memory estimate
stays far below 50 % of the available RAM), and the process list as 1, 2, 4, 8 and 12.

### 5.1 Sequential baselines

| n | Naive triple loop (s) | NumPy, 1 thread (s) |
|---|---|---|
| 50 | 0.0376 | 0.000016 |
| 100 | 0.2975 | 0.000070 |
| 150 | 0.9891 | 0.000192 |
| 200 | 2.3718 | 0.000501 |
| 500 | – | 0.008072 |
| 1000 | – | 0.063491 |
| 1500 | – | 0.195521 |
| 2000 | – | 0.352573 |

At `n = 200` the triple loop is about **4730x** slower than NumPy: the algorithm and the
memory access pattern matter more than the number of processes.

### 5.2 Parallel results

Speedup = sequential NumPy time / MPI total time, efficiency = speedup / processes.

| n | p=1 | p=2 | p=4 | p=8 | p=12 |
|---|---|---|---|---|---|
| 500 | 0.97 | 1.65 | **1.84** | 1.29 | 0.80 |
| 1000 | 1.32 | 2.21 | **2.21** | 1.73 | 1.16 |
| 1500 | 1.25 | 2.07 | **2.25** | 1.96 | 1.47 |
| 2000 | 0.99 | 1.68 | **1.90** | 1.71 | 1.40 |

Efficiency (speedup / p):

| n | p=1 | p=2 | p=4 | p=8 | p=12 |
|---|---|---|---|---|---|
| 500 | 0.97 | 0.82 | 0.46 | 0.16 | 0.07 |
| 1000 | 1.32 | 1.11 | 0.55 | 0.22 | 0.10 |
| 1500 | 1.25 | 1.04 | 0.56 | 0.25 | 0.12 |
| 2000 | 0.99 | 0.84 | 0.48 | 0.21 | 0.12 |

All 20 configurations passed the `np.allclose` verification, including the ones where the
row count does not divide evenly (`n = 500` with `p = 8`, `n = 1500` with `p = 8`).

**Interpretation.** The speedup peaks at four processes (1.84x for `n = 500` up to 2.25x
for `n = 1500`) and then falls: at 12 processes the total time is larger than at four,
because the communication per rank grows while the work per rank shrinks. On a 6-core
laptop this is the expected shape - the useful parallelism is exhausted around four to
eight ranks, and beyond that the `Bcast` of B, the scatter of A and the gather of C cost
more than the extra ranks save. The one-process speedups above 1 (1.32 at `n = 1000`,
1.25 at `n = 1500`) are a measurement artefact: the sequential baseline and the MPI run
are timed in separate processes, so clock boost and cache state differ.

Graphs: `results/execution_time.png`, `results/speedup.png`, `results/efficiency.png`,
`results/breakdown.png`, `results/naive_vs_numpy.png`.

## 6. Optimisations that are already in the code

* **Even row split with remainder distribution** — the largest and smallest block differ
  by at most one row, so no rank is idle for long (static, perfectly balanced load).
* **Collectives instead of point-to-point** — `Bcast`/`Scatterv`/`Gatherv` let MPI pick
  the best algorithm (e.g. shared-memory copy inside one node) and reduce latency.
* **No copies of A** — `A.reshape(-1)` is a view, and `np.matmul(..., out=local_C)`
  writes into the existing receive buffer.
* **Warm-up iteration** — removes first-touch page faults from the measurement.
* **Separate compute/communication timers** — makes the overhead visible instead of
  hiding it in a single number.

Possible further improvements: 2-D (block-cyclic) decomposition or SUMMA to reduce the
memory per rank from `O(n²)` to `O(n²/p)`, overlapping communication with computation,
and running across several physical machines (then `Bcast`/`Scatterv` really become
network operations and the numbers change a lot).

---

## 7. Limitations

* Measurements come from a laptop with 6 physical cores and only 1.2 GB of free RAM at
  run time; the absolute times are small (milliseconds), so the `n = 500` case is sensitive
  to noise and the one-process speedup is 0.97-1.32 instead of exactly 1.00.
* All ranks run on one node, so the communication cost is a shared-memory copy. On a real
  cluster the network latency would dominate much earlier.
* `float64` only; single precision would halve the communication volume.
* Verification is done on rank 0 only (the reference product costs one extra sequential
  matmul, which is excluded from the timings).

---

## 8. Rebuilding the documents

```bash
python make_documents.py
```

Reads `results/results.csv`, `results/sequential.csv` and `results/machine_info.json` and
regenerates `report/Project_Report.docx` and `slides/Presentation.pptx` with the numbers
of the machine you ran the benchmark on.
