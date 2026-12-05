# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the scRNA-seq Harmony Streamlit app (Windows).

Build:  pyinstaller app.spec
Output: dist/scRNA-Seq-Harmony-App/scRNA-Seq-Harmony-App.exe  (onedir)

Why onedir, not onefile: this bundle is big (scanpy + pandas + numba +
scipy + igraph + plotly + streamlit, roughly 1 GB). A onefile build would
unpack that whole gigabyte into a temp folder on EVERY launch — slow
startup, heavy disk churn, and it can fail outright on low-disk machines.
Onedir extracts once (when the user unzips the release) and then launches
fast. The GitHub Release ships the folder as one zip; the user unzips it
and double-clicks the .exe inside.

Windowed (console=False): no black console window pops up next to the app.
UPX is off: it can corrupt scipy/numba DLLs.
"""

from PyInstaller.utils.hooks import collect_all

# --- collect everything for the heavy scientific stack -------------------
# collect_all(pkg) returns (datas, binaries, hiddenimports) for a package:
# data files (e.g. Streamlit's static web assets, matplotlib's mpl-data),
# native DLLs (numba/llvmlite, igraph, pyarrow, sklearn, scipy), and the
# submodules each package imports dynamically at runtime.
datas = []
binaries = []
hiddenimports = []

for _pkg in [
    "streamlit",    # the web framework + its static assets
    "altair",       # streamlit's charting dep
    "tornado",      # streamlit's web server
    "blinker", "cachetools", "gitpython", "pydeck", "rich", "tenacity",
    "plotly",       # UMAP / violin / bar charts
    "matplotlib",   # paper-style UMAP figure + dot plots
    "numba", "llvmlite",   # JIT used by umap-learn / pynndescent
    "sklearn", "scipy",    # Harmony deps, stats, neighbors
    "scanpy", "anndata",   # the single-cell toolkit
    "harmonypy",            # batch correction
    "igraph", "leidenalg",  # Leiden clustering backends
    "pyarrow", "h5py",     # AnnData I/O
    "umap_learn", "pynndescent",
    "pandas", "numpy",
    "networkx", "seaborn", "statsmodels", "patsy", "formulaic",
    "joblib", "threadpoolctl", "natsort",
    "legacy-api-wrap", "scverse-misc",
]:
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hiddenimports += _h

# The Streamlit script itself, and the bundled LNP/Saline sample trios
# (downsampled geo_test set — 4 trios x 1,000 cells, ~20 MB) so the app
# works out of the box. The full trios are ~372 MB and cannot go in git
# (GitHub rejects files over 100 MB) — see sample_data/README.md.
datas += [
    ("app.py", "."),
    ("sample_data", "sample_data"),
]

# Belt and braces: every module app.py imports directly (verified by AST),
# plus the lazy imports inside its functions (igraph/leidenalg flavor
# check, scipy.stats, matplotlib.patheffects).
hiddenimports += [
    "streamlit", "streamlit.web.cli", "streamlit.runtime",
    "scanpy", "anndata", "pandas", "numpy",
    "matplotlib", "matplotlib.pyplot", "matplotlib.patheffects",
    "plotly", "plotly.express",
    "harmonypy", "numba",
    "igraph", "leidenalg",
    "scipy", "scipy.stats",
    "sklearn", "umap_learn", "pynndescent",
    "h5py", "pyarrow",
    "urllib.request", "urllib.error", "urllib.parse",
]

a = Analysis(
    ["launcher.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="scRNA-Seq-Harmony-App",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # windowed: no console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="scRNA-Seq-Harmony-App",
)
