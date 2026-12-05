# scRNA-seq Harmony App — Windows .exe

A desktop app for the Grayson lab: merge 10x Genomics single-cell
matrix trios across conditions, correct batch effects with Harmony, and
explore the result — condition-colored UMAPs, CD45⁺/CD45⁻ gating, automatic
cell-type annotation from the paper's marker panels, cluster discovery,
and a Gene Bot that answers questions from your own data.

**No Python needed to run it.** Download the .exe, double-click, and the
app opens in your browser.

## Download the app (for users)

1. Go to the repo's **Releases** page (right-hand sidebar on GitHub).
2. Download the latest `scRNA-Seq-Harmony-App-windows.zip`.
3. Right-click the zip → **Extract All** (or unzip it anywhere, e.g. your
   Desktop).
4. Open the extracted folder and double-click
   **`scRNA-Seq-Harmony-App.exe`**. The app opens in your browser at
   `http://localhost:8501`. No install, no Python, no terminal.
5. Load your own data with the upload box in the sidebar (10x matrix /
   features / barcodes trios), or try the built-in sample first: the
   `sample_data` folder holds a small LNP-vs-Saline test set — the real
   GSE283267 data downsampled to 1,000 cells per batch (4,000 cells
   total) — drag its 12 files into the upload box.

> **Windows SmartScreen warning:** the .exe is not code-signed yet, so
> Windows may show "Windows protected your PC". Click **More info** →
> **Run anyway**. Code-signing is a later step; the file is safe — it was
> built from this exact repo by GitHub Actions.

## System requirements

- Windows 10 or 11, 64-bit.
- About **2 GB free disk** for the extracted app folder.
- **RAM:** 8 GB is enough for smaller datasets (the ~52k-cell data runs
  fine); **12 GB or more is recommended** for the full 97k-cell Raslan
  set. Close other heavy programs while a big run is going.
- Internet is **not** needed for the analysis itself. Only the Gene Bot's
  pathway lookups (mygene.info, g:Profiler) need internet — everything
  else runs locally, and no expression data ever leaves your computer.

## Set up the repo and first release (for Raphael)

Everything in this folder is ready to push. You need a free GitHub
account (sign up at https://github.com/signup if you don't have one).

**1. Create an empty repo on GitHub** (do this in the browser):
- New repository, name it `scrna-harmony-app`, leave it **empty** — do
  NOT tick "Add a README", .gitignore, or a license (this folder already
  has all of those; ticking them would conflict with the push).

**2. Push this folder to it** (from a terminal, inside this folder):

```bash
git remote add origin https://github.com/<your-username>/scrna-harmony-app.git
git branch -M main
git push -u origin main
```

(Replace `<your-username>` with your GitHub username.)

**3. Trigger the first release build** — tag it and push the tag:

```bash
git tag v0.1.0
git push origin v0.1.0
```

**4. Download the .exe:** GitHub Actions builds it automatically (a few
minutes — the scientific libraries are big). When it finishes, the tag
has a **Release** with `scRNA-Seq-Harmony-App-windows.zip` attached.
Download it, unzip, double-click the .exe inside.

Every later push to `main` also builds the app and stores the zip as a
workflow artifact (Actions tab → latest run → Artifacts), so you can test
a new build without cutting a release. New releases are just a new tag:
`git tag v0.2.0 && git push origin v0.2.0`.

## If something goes wrong

- **Nothing opens after double-clicking:** wait 30–60 seconds — the first
  launch unpacks and starts the server. If still nothing, check
  `%TEMP%\scrna-harmony-app\LAUNCH_ERROR.txt` for a message.
- **"Port 8501 is already in use":** the launcher picks a free port
  automatically and opens that one instead.
- **The app opens but a run crashes:** the same limits apply as the
  Python version — the 97k-cell Raslan set needs the RAM above; close
  other programs and retry.
- **The GitHub build fails:** open the failed run in the Actions tab and
  read the failing step. The usual suspects are a package version that no
  longer installs on Windows, or a missing PyInstaller hidden import —
  both are fixable in `requirements.txt` / `app.spec`.

## What's in this folder

| File | What it is |
|---|---|
| `app.py` | The Streamlit app (current version, unchanged from the lab copy) |
| `launcher.py` | The .exe entry point — starts Streamlit headless, opens the browser |
| `app.spec` | PyInstaller build recipe (onedir, windowed, no console) |
| `requirements.txt` | Pinned package versions (taken from the working lab environment) |
| `.github/workflows/build-windows-exe.yml` | GitHub Actions: build on every push, Release on every `v*` tag |
| `sample_data/` | LNP-vs-Saline test trios, downsampled to 1,000 cells per batch (4,000 cells total, ~20 MB) |
| `run_app.py`, `run_app.bat` | The developer launcher (needs Python; for running from source) |

## How the packaging works (short version)

PyInstaller bundles the Python interpreter, the app, and every library
(scanpy, Harmony, numba, igraph, plotly, Streamlit…) into one folder
with a single .exe. It is built on a real Windows machine by GitHub
Actions, because PyInstaller can only build for the OS it runs on — a
Windows .exe cannot be built from Linux or macOS.
