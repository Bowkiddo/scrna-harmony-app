# Sample data bundled with the app

LNP-vs-Saline test set for trying the app without your own data: drag
all 12 files into the upload box in the sidebar.

- **Source:** the lab's own GSE283267 data (Yan et al. 2025, mouse lung,
  bleomycin + saline/LNP) — GSM8658895/96 (Saline) and GSM8658897/98
  (LNP), the same trios as `geo_test/` in the lab workspace.
- **Downsampled:** 1,000 cells per batch (seed 0), same 55,357 genes —
  4,000 cells total, ~20 MB. The full trios are ~372 MB and cannot live
  in git (GitHub rejects any file over 100 MB), so only this downsample
  is bundled.
- **Layout:** `LNP_BC1_*` / `LNP_BC2_*` / `Saline_BC1_*` / `Saline_BC2_*`,
  one matrix + features + barcodes trio per batch — the exact filename
  pattern the app parses (`<condition>_BC<batch>_<kind>`).
