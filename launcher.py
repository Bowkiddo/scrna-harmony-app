"""Launcher for the frozen scRNA-seq Harmony app (Windows .exe).

Double-click the .exe -> this starts Streamlit headless on localhost:8501
and opens the app in the default browser. No console window, no Python
needed on the machine.

When run unfrozen (``python launcher.py``) it does the same thing from the
source folder, which is handy for testing the frozen path.

Notes for the frozen build:
  * app.py is bundled as a data file, so it is found through
    ``sys._MEIPASS`` (PyInstaller's extraction dir) when frozen, or next
    to this script when run from source.
  * The app itself is unchanged (the numba threading guard at the top of
    app.py, ``sc.settings.n_jobs = 1`` and the ``set_num_threads`` clamp,
    runs as-is inside the frozen process).
  * Writable caches (numba, matplotlib) are redirected to %TEMP%, so the
    .exe also works when installed somewhere read-only like Program Files.
  * If port 8501 is already in use, a free port is picked instead and the
    browser opens that one.
"""

import os
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

DEFAULT_PORT = 8501


def resource_path(name):
    """Path to a file bundled with the app.

    Frozen (PyInstaller): inside sys._MEIPASS. Unfrozen: next to this file.
    """
    base = getattr(sys, "_MEIPASS", None)
    if base is None:
        base = Path(__file__).resolve().parent
    return Path(base) / name


def _pick_port(preferred=DEFAULT_PORT):
    """Use the preferred port when free, else any free port."""
    probe = socket.socket()
    try:
        probe.bind(("127.0.0.1", preferred))
        return preferred
    except OSError:
        pass
    finally:
        probe.close()
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _wait_for_server(port, timeout=180):
    """True once something answers on localhost:port (Streamlit is up)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def main():
    # Writable scratch area for caches (numba/matplotlib) and diagnostics.
    tmp = Path(tempfile.gettempdir()) / "scrna-harmony-app"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(tmp / "numba-cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(tmp / "mpl-config"))
    os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")

    app = resource_path("app.py")
    if not app.is_file():
        # Windowed .exe has no console to show an error in, so leave a
        # marker file the README points at.
        (tmp / "LAUNCH_ERROR.txt").write_text(
            f"app.py was not found next to the launcher ({app}).\n"
            "Re-extract the whole app folder and try again."
        )
        return 1

    port = _pick_port()

    def _open_browser_when_ready():
        if _wait_for_server(port):
            webbrowser.open(f"http://localhost:{port}")

    threading.Thread(target=_open_browser_when_ready, daemon=True).start()

    # Hand control to Streamlit's own CLI entry point (the supported
    # programmatic way to run a script: `streamlit run app.py`).
    #
    # --global.developmentMode false is REQUIRED in the frozen app:
    # Streamlit defaults developmentMode to True when its files are not in
    # site-packages (in the .exe they live in PyInstaller's temp dir), and
    # in development mode it refuses --server.port outright (v0.1.7 crash:
    # "server.port does not work when global.developmentMode is true").
    # Forcing it off here was verified end to end: without the flag the
    # server dies with that RuntimeError, with it the server starts.
    sys.argv = [
        "streamlit", "run", str(app),
        "--global.developmentMode", "false",
        "--server.port", str(port),
        "--server.address", "127.0.0.1",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    from streamlit.web import cli as stcli

    return stcli.main()


if __name__ == "__main__":
    sys.exit(main())
