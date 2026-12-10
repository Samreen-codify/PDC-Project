"""Machine detection helpers shared by the benchmark and the report generator.

Nothing in this project hard-codes hardware numbers.  This module answers three
questions at run time:

1. What machine am I running on?           -> ``machine_info()``
2. Which process counts should I try?      -> ``choose_process_counts()``
3. Which matrix sizes are safe to run?     -> ``choose_matrix_sizes()``

Only the Python standard library is used so the module also works on Windows
with MS-MPI and on Linux/macOS with Open MPI / MPICH.
"""

from __future__ import annotations

import ctypes
import os
import platform
import socket
import sys

# Element size of the matrices used by every program in this project.
BYTES_PER_ELEMENT = 8  # float64


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def _available_ram_bytes_windows() -> int:
    """Ask the Win32 API how much physical memory is currently available."""

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    # GlobalMemoryStatusEx returns 0 on failure.
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPhys)


def _available_ram_bytes_linux() -> int:
    """Read MemAvailable from /proc/meminfo (the kernel's best estimate)."""
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("MemAvailable not found in /proc/meminfo")


def available_ram_bytes() -> int:
    """Best-effort estimate of *available* (not total) physical RAM, in bytes."""
    try:
        if os.name == "nt":
            return _available_ram_bytes_windows()
        if sys.platform.startswith("linux"):
            return _available_ram_bytes_linux()
        # macOS / BSD fallback
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        # Never let a detection failure stop the benchmark.
        return 2 * 1024**3


def total_ram_bytes() -> int:
    """Total physical RAM in bytes."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.ullTotalPhys)
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# CPU / OS identification
# ---------------------------------------------------------------------------
def cpu_model() -> str:
    """Human readable CPU name (falls back to the platform string)."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith(("model name", "hardware", "cpu model")):
                        return line.split(":", 1)[1].strip()
        if os.name == "nt":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            import subprocess

            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown CPU"


def logical_cores() -> int:
    """Number of logical CPUs visible to this process (os.cpu_count)."""
    return os.cpu_count() or 1


def physical_cores() -> int | None:
    """Number of physical cores (None when it cannot be detected).

    Logical CPUs include SMT/hyper-threading siblings.  Knowing the physical
    core count is what makes it possible to explain why speedup stops growing
    once the number of processes exceeds it.
    """
    try:
        if sys.platform.startswith("linux"):
            pairs = set()
            current: dict[str, str] = {}
            with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        if current:
                            pairs.add((current.get("physical id"), current.get("core id")))
                        current = {}
                        continue
                    if ":" in line:
                        key, value = line.split(":", 1)
                        key = key.strip()
                        if key in ("physical id", "core id"):
                            current[key] = value.strip()
            pairs.discard((None, None))
            return len(pairs) or None
        if sys.platform == "darwin":
            import subprocess

            return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip())
        if os.name == "nt":
            import subprocess

            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).NumberOfCores"],
                text=True, timeout=15,
            )
            values = [int(x) for x in out.split() if x.strip().isdigit()]
            return sum(values) or None
    except Exception:
        return None
    return None


def machine_info() -> dict:
    """Collect every hardware fact the report needs, at run time."""
    cores = logical_cores()
    phys = physical_cores()
    avail = available_ram_bytes()
    return {
        "hostname": socket.gethostname(),
        "cpu_model": cpu_model(),
        "logical_cores": cores,
        "physical_cores": phys,
        "threads_per_core": round(cores / phys, 2) if phys else None,
        "total_ram_gb": round(total_ram_bytes() / 1024**3, 2),
        "available_ram_gb": round(avail / 1024**3, 2),
        "os": f"{platform.system()} {platform.release()}",
        "os_detail": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": _numpy_version(),
        "mpi_launcher": os.environ.get("MPIEXEC_PATH", "mpiexec"),
    }


def _numpy_version() -> str:
    try:
        import numpy

        return numpy.__version__
    except Exception:
        return "not installed"


# ---------------------------------------------------------------------------
# Experiment sizing
# ---------------------------------------------------------------------------
def choose_process_counts(max_cores: int | None = None) -> list[int]:
    """Process counts 1, 2, 4, 8, ... up to the core count, plus the core count.

    Example: on a 6-core laptop this returns [1, 2, 4, 6].
    """
    cores = max_cores or logical_cores()
    counts = []
    value = 1
    while value < cores:
        counts.append(value)
        value *= 2
    counts.append(cores)  # always test the physical core count itself
    return sorted(set(counts))


def estimate_peak_bytes(size: int, processes: int) -> int:
    """Rough peak memory for one MPI run.

    Rank 0 keeps A, B and C (3 matrices).  Every rank keeps a full copy of B and
    one row block of A and C.  Summed over all ranks this is at most
    ``3 * n^2 + n^2 + n^2`` elements, which we round up with a 25% safety margin.
    """
    elements = 3 * size**2 + 2 * size**2
    return int(elements * BYTES_PER_ELEMENT * 1.25)


def choose_matrix_sizes(
    candidates: tuple[int, ...] = (500, 1000, 1500, 2000),
    mem_fraction: float = 0.5,
    max_cores: int | None = None,
) -> list[int]:
    """Keep the default sizes whose estimated memory fits in *mem_fraction* of RAM.

    Sizes that do not fit are dropped; if even the smallest candidate does not
    fit, the list is scaled down until something fits, so the benchmark can
    always run on a small laptop.
    """
    budget = available_ram_bytes() * mem_fraction
    processes = max(choose_process_counts(max_cores))

    sizes = [n for n in candidates if estimate_peak_bytes(n, processes) <= budget]
    if sizes:
        return sizes

    n = candidates[0]
    while n > 64 and estimate_peak_bytes(n, processes) > budget:
        n //= 2
    return [n]


if __name__ == "__main__":  # small manual smoke test
    import json

    print(json.dumps(machine_info(), indent=2))
    print("process counts:", choose_process_counts())
    print("matrix sizes:  ", choose_matrix_sizes())
