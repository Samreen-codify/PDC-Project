# First run on Windows

Everything below is for a Windows laptop with **Microsoft MPI (MS-MPI)**. It takes about
10 minutes the first time, and about 15 seconds every time after that.

You need:

- Windows 10 or 11 (64-bit)
- Python 3.10 – 3.12 from <https://www.python.org/downloads/> (tick *Add python.exe to
  PATH* in the installer). Avoid the Microsoft Store version: it is sandboxed and breaks
  DLL loading.
- Git for Windows (<https://git-scm.com/download/win>)
- VS Code with the Microsoft **Python** extension

---

## 1. Install MS-MPI (once per machine)

1. Open <https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi>.
2. Download and run **`msmpisetup.exe`** (the runtime). This provides `mpiexec.exe` and
   `msmpi.dll`; the prebuilt `mpi4py` wheels link against it, so it is the part you
   really need.
3. Download and run **`msmpisdk.msi`** (the SDK) as well. It is only required if pip has
   to compile `mpi4py` from source, but it costs ~30 MB and removes a failure mode.
4. **Close every terminal and every VS Code window, then reopen them.** The installer
   edits `PATH`, and already-running processes keep the old one.

Check that the launcher is visible:

```powershell
mpiexec
```

You must see the *Microsoft MPI Startup Program* usage banner, not "not recognized".

## 2. Clone the project

In VS Code: `Ctrl+Shift+P` → **Git: Clone** →
`https://github.com/Samreen-codify/PDC-Project.git` → choose a folder → **Open**.

Or from PowerShell:

```powershell
cd $HOME
git clone https://github.com/Samreen-codify/PDC-Project.git
cd PDC-Project
code .
```

Clone to a short path such as `C:\Users\<you>\PDC-Project`. Avoid OneDrive-synced folders
and paths with spaces: MPI launchers and very long paths fail there in confusing ways.

When VS Code asks, click **Yes, I trust the authors** — the bundled
`.vscode/tasks.json` only works in a trusted folder.

## 3. Create the virtual environment

Open the integrated terminal (`Ctrl+backtick`) and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Your prompt must now start with `(.venv)`. Then press `Ctrl+Shift+P` →
**Python: Select Interpreter** → `./.venv/Scripts/python.exe`. The bottom-left status bar
must show `.venv` before you run anything.

## 4. Prove that MPI works

This is the step that catches almost every setup problem, so do it before the benchmark:

```powershell
mpiexec -n 2 python -c "from mpi4py import MPI; c=MPI.COMM_WORLD; print('rank', c.Get_rank(), 'of', c.Get_size())"
```

Expected output — **two** lines:

```
rank 0 of 2
rank 1 of 2
```

If you get one line, or `rank 0 of 1` twice, or an `MPI_Init` error, see
[Troubleshooting](#troubleshooting) before continuing.

## 5. Smoke test (10 seconds)

```powershell
python run_all.py --quick
```

Expected tail:

```
Saved 4 rows to C:\Users\...\PDC-Project\results\results.csv
Saved figures: breakdown.png, efficiency.png, execution_time.png, naive_vs_numpy.png, speedup.png
All done in 12.3s.
```

## 6. Full benchmark

```powershell
python run_all.py
```

Ends with `Saved 12 rows`. Duration depends on your CPU: the process list is
`1, 2, 4, 8, ...` up to `os.cpu_count()`, every configuration is launched 3 times with 3
timed repetitions, and the naive triple-loop baseline adds ~10 s. Expect 1–4 minutes on a
laptop.

In VS Code you can also press `Ctrl+Shift+B` (default task), or use
**Terminal → Run Task** to pick the quick test, a single `mpiexec` run with a size and
process-count pick-list, the plots, or the documents.

## 7. Read your own results

| File | What it contains |
|---|---|
| `results\results.csv` | one row per (size, processes): total / compute / comm time, speedup, efficiency, checksum, `verified` |
| `results\machine_info.json` | your CPU, physical and logical cores, RAM, Windows version, Python / NumPy / MPI versions |
| `results\*.png` | execution time, speedup vs. ideal, efficiency, computation vs. communication, naive vs. NumPy |

Click a PNG in the Explorer to preview it.

## 8. Rebuild the report and slides (optional)

```powershell
python make_documents.py
```

Rewrites `report\Project_Report.docx` and `slides\Presentation.pptx` with **your**
numbers. Open them by double-clicking in the Explorer. Skip this step if you want to keep
the documents exactly as committed.

## 9. Single runs for the presentation

```powershell
mpiexec -n 4 python mpi_matmul.py --size 2000 --repeats 3
mpiexec -n 3 python mpi_matmul.py --size 1000
python sequential.py --size 2000 --repeats 3
python sequential.py --size 200 --repeats 1 --naive
```

The output ends with `-> PASS` and a `RESULT {...}` line. The `n = 1000, p = 3` case is the
one worth showing on screen: it prints `rows=[334, 333, 333]` and proves that an uneven
split works.

---

## Warning: the benchmark overwrites the committed results

`python run_all.py` — even with `--quick` — replaces `results\results.csv` and the PNGs
with your machine's measurements, and the committed report/slides then no longer match
them. To restore the published version before you submit:

```powershell
git checkout -- results/ report/ slides/
git status
```

`git status` must print nothing.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `mpiexec : not recognized` | `PATH` not refreshed after the MS-MPI install | Close **all** terminals and VS Code, reopen |
| `ImportError: DLL load failed ... msmpi.dll` | Windows cannot find the runtime DLL | `setx MSMPI_BIN "C:\Program Files\Microsoft MPI\Bin"`, then reopen VS Code |
| `rank 0 of 1` printed twice | the terminal's Python is not the venv that has `mpi4py` | Activate the venv, `Ctrl+Shift+P` → Select Interpreter → `.venv` |
| `pip install mpi4py` compiles and fails | no wheel for your Python version **and** no SDK | Install `msmpisdk.msi`, or create the venv with `py -3.12 -m venv .venv` |
| Windows Firewall popup on the first run | MS-MPI opens local sockets | Allow access on **Private** networks |
| `ModuleNotFoundError: mpi4py` | wrong interpreter | `.\.venv\Scripts\Activate.ps1` |
| Nothing happens, no output | you pressed Run/F5 on `mpi_matmul.py` | Use the terminal or `Ctrl+Shift+B`: an MPI program must be started by `mpiexec` |
| Numbers differ from the committed ones | different machine, different core count | expected — the report is rebuilt from your own CSV |

Do **not** use WSL for this project: MS-MPI is native Windows and works out of the box,
while WSL would put you back into the Linux / Open MPI setup below.

---

## Appendix: Linux and macOS

```bash
sudo apt install -y openmpi-bin libopenmpi-dev     # Debian/Ubuntu
# Fedora: sudo dnf install openmpi openmpi-devel
# macOS : brew install open-mpi

python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

mpiexec -n 2 python -c "from mpi4py import MPI; c=MPI.COMM_WORLD; print('rank', c.Get_rank(), 'of', c.Get_size())"
python run_all.py
```

If Open MPI reports *"not enough slots available"*, it sees fewer slots than
`os.cpu_count()` (a laptop with SMT has half as many physical cores). Add
`--oversubscribe`; `benchmark.py` and the VS Code task already do this automatically.
