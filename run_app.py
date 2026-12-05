"""One-click launcher for the scRNA-seq Harmony app (Windows-first, Mac/Linux OK).

Double-click run_app.bat (Windows) or run:  python run_app.py

What it does, in order:
  1. Checks Python is 3.10+ and app.py sits next to this file.
  2. Creates a virtual environment (.venv-app) on first run.
  3. Installs the app's packages into it on first run (a few minutes,
     ~500 MB of downloads — pip can sit quietly at the end while it
     checks for conflicts; that's normal, don't Ctrl+C it).
  4. Warns if the machine has < 12 GB of RAM (8 GB runs the 52k-cell
     data fine; the 97k-cell Raslan set is the heavier one).
  5. Starts Streamlit and opens the app in your browser
     (http://localhost:8501). Press Ctrl+C in this window to stop it.

Later runs reuse the environment and start in seconds. To force a clean
reinstall (e.g. after a broken install):  python run_app.py --reinstall
"""
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app.py"
VENV = ROOT / ".venv-app"

DEPS = ["streamlit", "scanpy", "harmonypy", "leidenalg", "igraph", "matplotlib", "plotly"]

MIN_PYTHON = (3, 10)


def fail(msg):
    print(f"\nERROR: {msg}\n")
    sys.exit(1)


def venv_python():
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def total_ram_gb():
    """Total physical RAM in GB, or None when it can't be determined."""
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / (1024 ** 3)
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"],
                                          text=True)
            return int(out.strip()) / (1024 ** 3)
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        return None
    return None


def run(cmd, check=True):
    return subprocess.run(cmd, check=check)


def deps_ok(python):
    probe = "import streamlit, scanpy, harmonypy, leidenalg, igraph, matplotlib, plotly"
    result = subprocess.run([str(python), "-c", probe],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0


def main():
    if sys.version_info < MIN_PYTHON:
        fail(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is required "
             f"(you have {sys.version.split()[0]}). "
             "Install Python 3.12 from https://www.python.org/downloads/ "
             "and tick 'Add python.exe to PATH' during setup.")
    if not APP.is_file():
        fail(f"app.py was not found next to this script ({ROOT}). "
             "Put run_app.py, run_app.bat and app.py in the same folder.")

    print("scRNA-seq Harmony app — local launcher")
    print(f"Folder: {ROOT}")

    ram = total_ram_gb()
    if ram is not None:
        print(f"RAM: {ram:.1f} GB")
        if ram < 12:
            print("Note: with less than 12 GB of RAM the 52k-cell data runs "
                  "fine, but the 97k-cell Raslan set is heavier — close other "
                  "programs while it runs. If it ever struggles, Colab is "
                  "still the fallback for that dataset.")
    else:
        print("RAM: could not be determined — skipping the memory check.")

    python = venv_python()
    if "--reinstall" in sys.argv and VENV.exists():
        print("Removing the old environment for a clean reinstall...")
        shutil.rmtree(VENV)

    if not python.is_file():
        print("Creating the app's environment (.venv-app) — first run only...")
        run([sys.executable, "-m", "venv", str(VENV)])

    if not deps_ok(python):
        print("Installing packages into .venv-app — first run only, a few minutes.")
        print("(pip can sit quietly near the end while it checks for "
              "conflicts — that's normal, don't close the window.)")
        run([str(python), "-m", "pip", "install", "--upgrade", "pip"])
        run([str(python), "-m", "pip", "install", *DEPS])
        if not deps_ok(python):
            fail("The install finished but the packages still don't import. "
                 "Delete the .venv-app folder and run this again, or run "
                 "it from Colab instead.")
    else:
        print("Packages already installed — skipping the install step.")

    print("\nStarting the app — it will open in your browser at "
          "http://localhost:8501")
    print("Press Ctrl+C in this window to stop it.\n")
    run([str(python), "-m", "streamlit", "run", str(APP)], check=False)


if __name__ == "__main__":
    main()
