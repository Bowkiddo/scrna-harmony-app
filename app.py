import os
import re
import gzip
import json
import tempfile
import urllib.request
import urllib.error
import urllib.parse
from collections import defaultdict

import streamlit as st
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import harmonypy as hm

# --- Threading guard (v16): in Colab, numba only launches 2 threads, but
# sc.pp.neighbors hands pynndescent whatever sc.settings.n_jobs holds, and
# pynndescent passes it straight to numba.set_num_threads — asking for more
# than 2 (or 0) raises "ValueError: The number of threads must be between
# 1 and 2" and kills the run at the first neighbors call (Nov 17, 2026,
# Grayson-lab data). Force one thread for the neighbor search — always
# valid, and a fixed thread count keeps NNDescent deterministic (see v15) —
# and clamp any other set_num_threads call into the valid range as a safety
# net, so a future library version asking for more (or -1/0) can't crash the
# run. Verified headless in test_numba_threads.py under NUMBA_NUM_THREADS=2
# (Colab's limit): n_jobs=4 and n_jobs=0 both reproduce the exact error
# without the fix, and neighbors + UMAP run clean with it.
import numba as _numba

sc.settings.n_jobs = 1
_NUMBA_MAX_THREADS = max(1, int(_numba.config.NUMBA_NUM_THREADS))
_orig_set_num_threads = _numba.set_num_threads


def _clamped_set_num_threads(n):
    if isinstance(n, (int, np.integer)) and not isinstance(n, bool):
        n = max(1, min(int(n), _NUMBA_MAX_THREADS))
    return _orig_set_num_threads(n)


_numba.set_num_threads = _clamped_set_num_threads

st.set_page_config(page_title="Multi-Condition scRNA-Seq Integration", layout="wide")

st.title("🧬 Multi-Condition scRNA-Seq Batch Correction")
st.write(
    "Drag & drop all your 10x Genomics matrix trios at once — the app reads the condition, "
    "batch (BC#) and file kind from each filename (e.g. **H_pos_BC1_matrix.mtx.gz**), merges "
    "batches within each condition, and integrates everything with Harmony. "
    "Then gate CD45⁺ / CD45⁻ compartments via *Ptprc* expression, overlay any gene on the UMAPs, "
    "auto-annotate cell types with the paper's marker panels, and ask the local Gene Bot about any gene."
)

MAX_PLOT_POINTS = 25_000  # scatter plots are downsampled past this for speed

# Initialize session-state keys up front so no read can ever KeyError,
# even on the very first run before any data has been processed.
if "adata_full" not in st.session_state:
    st.session_state["adata_full"] = None
if "adata_hvg" not in st.session_state:
    st.session_state["adata_hvg"] = None


# ------------------------------------------------------------------ helpers
def save_as_gz(uploaded_file, target_path_gz):
    """Save an upload as .gz (pass through if already gzipped)."""
    if uploaded_file.name.endswith(".gz"):
        with open(target_path_gz, "wb") as f_out:
            f_out.write(uploaded_file.getbuffer())
    else:
        with gzip.open(target_path_gz, "wb") as f_out:
            f_out.write(uploaded_file.getbuffer())


def find_gene(adata, query):
    """Case-insensitive gene lookup, so 'PTPRC' matches mouse 'Ptprc'."""
    q = query.strip()
    if q in adata.var_names:
        return q
    hits = adata.var_names[adata.var_names.str.lower() == q.lower()]
    return hits[0] if len(hits) else None


def get_logexpr(adata, gene):
    """Log-normalized expression vector for one gene (sparse-safe)."""
    v = adata[:, gene].X
    arr = v.toarray().ravel() if hasattr(v, "toarray") else np.asarray(v).ravel()
    return arr.astype(np.float32)


def downsample_idx(n, seed=0):
    if n <= MAX_PLOT_POINTS:
        return np.arange(n)
    return np.sort(np.random.RandomState(seed).choice(n, MAX_PLOT_POINTS, replace=False))


# Canonical marker panels from the paper (Tables S2–S3). All symbols verified
# present in the data; mouse-style capitalization matches the 10x feature files.
STRUCTURAL_MARKERS = {  # scored on CD45- cells
    "LEC": ["Prox1", "Mmrn1", "Ccl21a", "Nrp2"],
    "gCAP": ["Ptprb", "Aplnr", "Gpihbp1"],
    "aCAP": ["Ednrb", "Apln", "Chst1", "Car4", "Hpgd", "Acap2"],
    "VEC": ["Gja5", "Bmx", "Ephb4", "Ackr3"],
    "AF1": ["Tcf21", "Wnt2", "Mfap4"],
    "AF2": ["Cdon", "Mfap5", "Scara5", "Col14a1"],
    "Pericyte": ["Pdgfrb", "Cspg4", "Des"],
    "ASMC": ["Acta2", "Des"],
    "Mesothelial": ["Upk3b", "Wt1", "Msln"],
    "AT1": ["Ager", "Rtkn2", "Sema3b", "Pdpn", "Hopx"],
    "AT2": ["Lamp3", "Abca3", "Kcnj15", "Sftpc", "Sftpa1"],
    "Club": ["Scgb3a2", "Scgb1a1", "Cyp2f2", "Lypd2", "Bpifb1"],
    "Ciliated": ["Foxj1", "Rsph1", "Cdhr3", "Cdhr4"],
    "Megakaryocyte": ["Itga2b", "Gp1bb", "Itgb3"],
}
IMMUNE_MARKERS = {  # scored on CD45+ cells
    "Mature DC": ["Ccr7", "Lad1"],
    "Plasmacytoid DC": ["Siglech", "Tcf4", "Ccr9"],
    "DC1": ["Clec9a", "Flt3", "Zbtb46"],
    "DC2": ["Clec10a", "Fcgr2b"],
    "Alveolar Mph": ["Fcgr1", "Adgre1", "Siglec1", "Abcg1", "Fabp4", "Pparg", "Marco", "Siglecf"],
    "M2-like Mph": ["Mrc1", "Tgfb1"],
    "Nonclassical Mon": ["Cd52", "Fcgr3"],
    "S100a8/9+ Mon": ["S100a8", "S100a9"],
    "Naive CD4 T": ["Cd3e", "Cd4", "Cd40lg", "Ccr7", "Sell", "Lef1"],
    "CD4 TRM": ["Cd3e", "Cd4", "Cd40lg", "Cxcr6", "Itga1", "Cd69", "Itgae"],
    "Treg": ["Cd3e", "Cd4", "Cd40lg", "Il2ra", "Foxp3", "Izumo1r", "Ctla4"],
    "Naive CD8 T": ["Cd3e", "Cd8a", "Cd8b1", "Ccr7", "Sell", "Tcf7", "Il7r"],
    "γδ T": ["Cd3e", "Il23r", "Trdc", "Tcrg-C1"],
    "B": ["Cd19", "Ms4a1", "Bank1"],
    "ILC": ["Il1rl1", "Klrg1", "Gata3"],
    "NK": ["Nkg7", "Klrd1", "Klrc1"],
    "Neutrophil": ["S100a8", "S100a9", "Mmp9", "Il1b", "Csf3r"],
    "Mast": ["Kit"],
}


def score_marker_sets(adata_expr, marker_dict, progress_cb=None):
    """score_genes per cell type on log-normalized data.

    Returns (scores, support, panel_sizes): scores is a DataFrame (cells ×
    types); support is the per-cell count of detected panel genes; panel_sizes
    maps each type to how many of its panel genes are present in the data.
    """
    scores = pd.DataFrame(index=adata_expr.obs_names)
    support = pd.DataFrame(index=adata_expr.obs_names)
    panel_sizes = {}
    for ctype, genes in marker_dict.items():
        present = [g for g in genes if g in adata_expr.var_names]
        panel_sizes[ctype] = len(present)
        if not present:
            continue
        sname = f"__score_{ctype}"
        sc.tl.score_genes(adata_expr, gene_list=present, score_name=sname, random_state=0)
        scores[ctype] = adata_expr.obs[sname].to_numpy()
        del adata_expr.obs[sname]
        sub = adata_expr[:, present].X
        arr = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
        support[ctype] = (arr > 0).sum(axis=1)
        if progress_cb is not None:
            progress_cb()
    return scores, support, panel_sizes


def _assign_labels(scores, support, panel_sizes):
    """Each cell's best-scoring panel, with a small-panel support rule.

    Panels with at most 3 genes in the data must have at least 2 of those
    genes detected in the cell before they may claim it — otherwise a single
    promiscuous gene (e.g. Itgb3, the only detected member of the paper's
    Megakaryocyte panel in most cells) can impersonate a whole marker
    program. Larger panels are unaffected; 1-gene panels keep their single
    gene as the bar. Cells whose best eligible score is ≤ 0 are 'Unassigned'.
    """
    masked = scores.copy()
    for ctype in scores.columns:
        n = panel_sizes.get(ctype, 0)
        need = min(2, n) if 1 < n <= 3 else 1
        if need > 1 and ctype in support.columns:
            masked.loc[support[ctype] < need, ctype] = -np.inf
    best = masked.idxmax(axis=1)
    conf = masked.max(axis=1)
    return best.where(conf > 0, "Unassigned")


def cell_confidence(scores, support, panel_sizes):
    """Per-cell call confidence, using the same masking as _assign_labels.

    Returns a DataFrame with top_score (best eligible panel score) and margin
    (top minus runner-up eligible score; equal to top_score when only one
    panel is eligible). Cells whose best eligible score is ≤ 0 are Unassigned
    and get margin 0 — they can never anchor a smoothing vote.
    """
    masked = scores.copy()
    for ctype in scores.columns:
        n = panel_sizes.get(ctype, 0)
        need = min(2, n) if 1 < n <= 3 else 1
        if need > 1 and ctype in support.columns:
            masked.loc[support[ctype] < need, ctype] = -np.inf
    if scores.shape[1] == 0:
        return pd.DataFrame({"top_score": 0.0, "margin": 0.0}, index=scores.index)
    arr = masked.to_numpy(dtype=float)
    if arr.shape[1] >= 2:
        part = np.partition(arr, -2, axis=1)
        top, second = part[:, -1], part[:, -2]
    else:
        top = arr[:, 0]
        second = np.full(len(top), -np.inf)
    margin = np.where(np.isneginf(second), top, top - second)
    margin = np.where(top <= 0, 0.0, margin)
    top = np.where(np.isneginf(top), 0.0, top)
    return pd.DataFrame({"top_score": top, "margin": margin}, index=scores.index)


def predict_cell_types(adata_expr, status_series, progress_cb=None, return_confidence=False):
    """Compartment-aware best-match cell type per cell (paper marker panels).

    CD45- cells are scored on structural types, CD45+ on immune types; anything
    else is scored on both. Cells whose best score is ≤ 0 become 'Unassigned'.
    With return_confidence=True, returns (pred, conf) where conf holds each
    cell's top_score and margin (see cell_confidence).
    """
    pred = pd.Series("Unassigned", index=adata_expr.obs_names)
    conf = pd.DataFrame({"top_score": 0.0, "margin": 0.0}, index=adata_expr.obs_names)
    panels = [("CD45-", STRUCTURAL_MARKERS), ("CD45+", IMMUNE_MARKERS)]
    scored_any = pd.Series(False, index=adata_expr.obs_names)
    for want, markers in panels:
        mask = (status_series == want).to_numpy()
        if not mask.any():
            continue
        sub = adata_expr[mask].copy()
        s, sup, sizes = score_marker_sets(sub, markers, progress_cb)
        if s.shape[1]:
            lab = _assign_labels(s, sup, sizes)
            pred.loc[lab.index] = lab.to_numpy()
            conf.loc[lab.index] = cell_confidence(s, sup, sizes).to_numpy()
            scored_any.loc[sub.obs_names] = True
    rest = ~scored_any.to_numpy()
    if rest.any():
        sub = adata_expr[rest].copy()
        s, sup, sizes = score_marker_sets(
            sub, {**STRUCTURAL_MARKERS, **IMMUNE_MARKERS}, progress_cb)
        if s.shape[1]:
            lab = _assign_labels(s, sup, sizes)
            pred.loc[lab.index] = lab.to_numpy()
            conf.loc[lab.index] = cell_confidence(s, sup, sizes).to_numpy()
    return (pred, conf) if return_confidence else pred


def _leiden_flavor():
    """Leiden backend for sc.tl.leiden: prefer 'igraph' (orders of magnitude
    faster than 'leidenalg', per the scanpy FutureWarning), fall back to
    'leidenalg' when igraph is not installed; None when neither is."""
    try:
        import igraph  # noqa: F401
        return "igraph"
    except ImportError:
        pass
    try:
        import leidenalg  # noqa: F401
        return "leidenalg"
    except ImportError:
        return None


def smooth_by_leiden(adata_hvg_obj, raw_pred, min_frac=0.5, anchors=None):
    """Majority-vote smoothing of per-cell labels within Leiden clusters (Harmony space).

    The vote is taken separately within each CD45 compartment, so a label can
    never cross the CD45+/CD45- boundary through a mixed cluster. A group's
    cells are relabeled only when one label wins a strict majority (>50%) of
    the group's assigned cells; otherwise each cell keeps its own label. A
    bare plurality used to erase minority types that share a cluster with a
    dominant neighbor (AT2 cells inside Club-majority clusters vanished on a
    bleomycin-injury dataset) — the majority bar prevents that.

    anchors (optional boolean Series, same index as raw_pred): anchored cells
    keep their per-cell label no matter the cluster vote, but still count
    toward the group's majority — so confident cells anchor their ambiguous
    neighbors without being dragged themselves. With anchors=None this is
    exactly the v8 strict-majority rule.
    """
    flavor = _leiden_flavor()
    if flavor is None:
        return raw_pred
    sc.pp.neighbors(adata_hvg_obj, n_neighbors=15, use_rep="X_pca_harmony",
                    key_added="neighbors_ct")
    sc.tl.leiden(adata_hvg_obj, resolution=0.8, neighbors_key="neighbors_ct",
                 key_added="leiden_ct", random_state=0, flavor=flavor)

    df = pd.DataFrame({"cluster": adata_hvg_obj.obs["leiden_ct"].astype(str).to_numpy(),
                       "pred": raw_pred.to_numpy()}, index=raw_pred.index)
    group_cols = ["cluster"]
    # Smoothing votes within the annotation compartments (FACS labels when
    # available, else the transcript gate) — never across them.
    comp_col = ("annot_status" if "annot_status" in adata_hvg_obj.obs.columns
                else "cd45_status")
    if comp_col in adata_hvg_obj.obs.columns:
        df["comp"] = adata_hvg_obj.obs[comp_col].astype(str).to_numpy()
        group_cols.append("comp")
    if anchors is not None:
        df["anchored"] = anchors.reindex(df.index).fillna(False).to_numpy(dtype=bool)
    else:
        df["anchored"] = False
    pred_arr = df["pred"].to_numpy()
    anch_arr = df["anchored"].to_numpy()
    final = pred_arr.copy()
    for pos in df.groupby(group_cols, observed=True).indices.values():
        assigned = pred_arr[pos][pred_arr[pos] != "Unassigned"]
        if not len(assigned):
            continue
        vals, counts = np.unique(assigned, return_counts=True)
        top_i = int(counts.argmax())
        if counts[top_i] / len(assigned) > min_frac:
            move = pos[~anch_arr[pos]]
            final[move] = vals[top_i]
    return pd.Series(final, index=raw_pred.index)


# Anchor cutoffs for confidence-anchored smoothing (v9): a per-cell call anchors
# its cluster vote only when it is both clearly positive and ahead of the
# runner-up. Calibrated on Raphael's H data + the GSE283267 bleomycin data
# (see test_v9_sweep.py): looser bars rescued more AT2 on both datasets with
# leakage still 0, but bars below these start anchoring near-coin-flip calls
# (top score under 0.2, margin under 0.1), which would switch smoothing off
# for most of the map. Tune here if a new dataset behaves oddly.
ANCHOR_TOP_MIN = 0.2
ANCHOR_MARGIN_MIN = 0.1

# Auto-naming cutoffs for cluster suggestions (v13): a cluster is named
# without review only when its pseudobulk panel score is clearly positive,
# ahead of the runner-up, and its evidence agrees. For ordinary clusters
# that means at least half the assigned cells agree with the suggestion.
# For rescued clusters — ones the gate left Unassigned and had to be
# re-scored on both panels — per-cell labels are unreliable by construction
# (dropout), so the bar is only that at least some assigned cell agrees:
# the score and margin carry the decision. Calibrated on Raphael's H data
# + the Raslan GSE264151 downsample (see test_v13_autoname.py). Tune here
# if a new dataset behaves oddly.
CLUSTER_AUTO_TOP_MIN = 0.2
CLUSTER_AUTO_MARGIN_MIN = 0.1
CLUSTER_AUTO_SUPPORT_MIN = 0.5
CLUSTER_AUTO_RESCUE_SUPPORT_MIN = 0.1


def suggest_cluster_names(adata_full, cluster_series, status_series, cell_labels=None,
                          top_genes=None):
    """Name each Leiden cluster from its mean expression profile.

    Each cluster becomes one pseudobulk profile (mean log-normalized
    expression of its cells) and is scored against the paper marker panels
    with the same best-match machinery as per-cell annotation
    (predict_cell_types), using the cluster's majority compartment. Support
    is the share of the cluster's *assigned* cells whose per-cell label
    agrees with the suggestion (NaN when the cluster has no assigned cells).
    Recall is the share of the suggested panel's genes that appear among
    the cluster's top-20 marker genes (NaN when top_genes is not given),
    reported for review: it is not part of the auto rule, because the
    panels are small (2–7 genes) and a panel gene can be genuinely
    expressed without cracking a cluster's top-20 most differential genes.

    A cluster is auto-named when its best panel score and margin clear the
    thresholds above and its evidence agrees: for ordinary clusters that
    means support ≥ 0.5 when per-cell labels exist; for rescued clusters —
    ones the gate left Unassigned and had to be re-scored on both panels —
    per-cell labels are unreliable by construction (dropout), so the bar is
    only that at least some assigned cell agrees with the suggestion.
    Returns a DataFrame indexed by cluster with label, top_score, margin,
    support, recall, rescued, n_cells, compartment and auto.
    """
    clusters = sorted(pd.unique(cluster_series),
                      key=lambda x: int(x) if str(x).isdigit() else str(x))
    X = adata_full.X
    status_arr = status_series.to_numpy()
    profiles, comp, n_cells = [], [], []
    for c in clusters:
        mask = (cluster_series.to_numpy() == c)
        profiles.append(np.asarray(X[mask].mean(axis=0)).ravel())
        comp.append(pd.Series(status_arr[mask]).mode().iloc[0])
        n_cells.append(int(mask.sum()))
    clu = ad.AnnData(X=np.vstack(profiles).astype(np.float32))
    clu.var_names = adata_full.var_names
    clu.obs_names = [str(c) for c in clusters]
    labels, conf = predict_cell_types(
        clu, pd.Series(comp, index=clu.obs_names), return_confidence=True)
    # Rescue pass: a cluster the gate left Unassigned is re-scored on both
    # panels. Its markers are stronger evidence than the gate — Ptprc dropout
    # puts real B cells on the CD45- side, where the in-compartment scorer
    # can never name them (validated on Raslan: a 1,654-cell B-marker
    # cluster scored ~0 until re-scored on both panels).
    rescued = [False] * len(clusters)
    unass_idx = [i for i, lab in enumerate(labels) if lab == "Unassigned"]
    if unass_idx:
        sub = clu[unass_idx].copy()
        sub_labels, sub_conf = predict_cell_types(
            sub, pd.Series(["other"] * len(unass_idx), index=sub.obs_names),
            return_confidence=True)
        for j, i in enumerate(unass_idx):
            labels.iat[i] = sub_labels.iloc[j]
            conf.iloc[i] = sub_conf.iloc[j]
            rescued[i] = True
    panels = {**STRUCTURAL_MARKERS, **IMMUNE_MARKERS}
    rows = []
    for i, c in enumerate(clusters):
        mask = (cluster_series.to_numpy() == c)
        support = np.nan
        if cell_labels is not None:
            lab = cell_labels.to_numpy()[mask]
            assigned = lab != "Unassigned"
            if assigned.sum() > 0:
                support = float((lab[assigned] == labels.iloc[i]).mean())
        recall = np.nan
        if top_genes is not None and c in top_genes:
            panel_genes = set(panels.get(labels.iloc[i], []))
            top = [g for g in top_genes[c][:20]]
            if panel_genes and top:
                recall = float(len([g for g in panel_genes if g in top])
                               / len(panel_genes))
        if rescued[i]:
            auto = bool(conf["top_score"].iloc[i] >= CLUSTER_AUTO_TOP_MIN
                        and conf["margin"].iloc[i] >= CLUSTER_AUTO_MARGIN_MIN
                        and (np.isnan(support)
                             or support >= CLUSTER_AUTO_RESCUE_SUPPORT_MIN))
        else:
            auto = bool(conf["top_score"].iloc[i] >= CLUSTER_AUTO_TOP_MIN
                        and conf["margin"].iloc[i] >= CLUSTER_AUTO_MARGIN_MIN
                        and (np.isnan(support)
                             or support >= CLUSTER_AUTO_SUPPORT_MIN))
        rows.append({
            "cluster": c, "label": labels.iloc[i],
            "top_score": float(conf["top_score"].iloc[i]),
            "margin": float(conf["margin"].iloc[i]),
            "support": support, "recall": recall, "rescued": rescued[i],
            "n_cells": n_cells[i], "compartment": comp[i], "auto": auto,
        })
    return pd.DataFrame(rows).set_index("cluster")

# Panel-health flag thresholds for the dataset fingerprint.
PANEL_ABSENT_PCT = 0.5   # fewer than half the panel's genes present in the data
PANEL_LOW_DET = 0.02     # present genes detected in under 2% of cells on average


def dataset_fingerprint(adata_full):
    """Auto-detected dataset profile (pure function — no Streamlit, testable).

    Organism from exact gene symbols (mouse Ptprc / mt- vs human PTPRC / MT-);
    sample layout from condition names (_pos/_neg sorted fractions vs whole
    tissue) plus the per-batch CD45-gene detection spread; QC from the
    scanpy QC columns computed at merge time; panel health from how many of
    each panel's genes are present in the data and how often they are detected.
    """
    var = adata_full.var_names
    has_ptprc = "Ptprc" in var
    has_PTPRC = "PTPRC" in var
    n_mt_mouse = int(var.str.startswith("mt-").sum())
    n_mt_human = int(var.str.startswith("MT-").sum())
    mouse_ev = has_ptprc or n_mt_mouse > 0
    human_ev = has_PTPRC or n_mt_human > 0
    if mouse_ev and not human_ev:
        organism = "mouse"
    elif human_ev and not mouse_ev:
        organism = "human"
    else:
        organism = "unclear"
    cd45_default = "Ptprc" if has_ptprc else "PTPRC" if has_PTPRC else "Ptprc"

    obs = adata_full.obs
    conds = sorted(obs["condition"].astype(str).unique()) if "condition" in obs.columns else []
    sorted_like = any(c.endswith("_pos") or c.endswith("_neg") for c in conds)
    layout = "sorted fractions" if sorted_like else "whole tissue / unsorted"

    batch_det = {}
    if cd45_default in var and "batch" in obs.columns:
        v = adata_full[:, cd45_default].X
        arr = v.toarray().ravel() if hasattr(v, "toarray") else np.asarray(v).ravel()
        batch_det = (pd.Series((arr > 0).astype(float),
                               index=obs["batch"].astype(str).to_numpy())
                     .groupby(level=0).mean().round(3).to_dict())

    qc = {"n_cells": int(adata_full.n_obs), "n_genes": int(adata_full.n_vars)}
    for col, key in [("total_counts", "median_total_counts"),
                     ("n_genes_by_counts", "median_genes_per_cell"),
                     ("pct_counts_mt", "median_pct_mt")]:
        if col in obs.columns:
            qc[key] = float(np.median(obs[col].to_numpy()))

    all_panels = ([("CD45-", ct, g) for ct, g in STRUCTURAL_MARKERS.items()] +
                  [("CD45+", ct, g) for ct, g in IMMUNE_MARKERS.items()])
    present_set = set(var)
    union_genes = sorted({g for _, _, gs in all_panels for g in gs})
    avail = [g for g in union_genes if g in present_set]
    det = {}
    if avail:
        sub = adata_full[:, avail].X
        a = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
        det = {g: float((a[:, i] > 0).mean()) for i, g in enumerate(avail)}
    rows = []
    for comp, ct, genes in all_panels:
        pres = [g for g in genes if g in present_set]
        mean_det = float(np.mean([det[g] for g in pres])) if pres else 0.0
        rows.append({"compartment": comp, "cell_type": ct, "panel_genes": len(genes),
                     "genes_present": len(pres),
                     "pct_present": len(pres) / len(genes),
                     "mean_detection": mean_det})
    return {"organism": organism, "cd45_default": cd45_default,
            "layout": layout, "conditions": conds,
            "batch_cd45_detection": batch_det, "qc": qc,
            "panel_health": pd.DataFrame(rows)}


def facs_status_from_conditions(conditions):
    """Per-cell FACS compartment from condition names (pure function, testable).

    A condition ending in '_pos' is the sorted CD45+ fraction, '_neg' the
    sorted CD45- fraction; anything else carries no sort information and
    returns None for those cells, so callers fall back to the transcript gate
    there. This is the ground-truth sort — unlike Ptprc expression it cannot
    drop out — which is why v11 uses it for the annotation split when present.
    """
    out = []
    for c in conditions:
        cs = str(c)
        if cs.endswith("_pos"):
            out.append("CD45+")
        elif cs.endswith("_neg"):
            out.append("CD45-")
        else:
            out.append(None)
    return out


def paper_style_umap(adata_obj, label_col="cell_type"):
    """Two-panel UMAP (CD45- | CD45+) colored by cell type labels, with paper-style
    leader lines — mirroring Fig. 1C of the paper.

    Strict panel separation (v10): each panel draws ONLY the cells that belong
    to it. For paper-panel labels, a type belongs to the compartment its panel
    was scored on — an immune label can never appear in the CD45- panel or
    vice versa, and cells whose label doesn't match the panel are not drawn at
    all (previously they were drawn grey, which still left the other
    compartment's blob shapes faintly visible). For manual labels, each type
    belongs to the compartment holding the majority of its cells, so a
    boundary-spanning cluster is named on one side only. Unassigned is not a
    cell type, so it is drawn in light grey with no leader label in both
    panels; the counts line under the figure reports it. Cells hidden by the
    separation are counted in that line too — a nonzero count on paper-panel
    labels means the CD45 gate moved after annotation ran (re-run annotation).
    """
    from matplotlib import patheffects
    coords = np.asarray(adata_obj.obsm["X_umap_harmony"])
    ctype = adata_obj.obs[label_col].astype(str)
    # Panels follow the annotation compartments (FACS labels when available,
    # else the transcript gate), so the figure and the annotation agree.
    # The caption names the split actually used: annot_status exists even
    # when it holds gate values, so keying off the column (the old code)
    # wrongly said FACS on unsorted data. uns["annot_split"] is set in the
    # annotation block; fall back to the condition names when it is absent.
    comp_col = ("annot_status" if "annot_status" in adata_obj.obs.columns
                else "cd45_status")
    comp = adata_obj.obs[comp_col].astype(str)
    split_label = adata_obj.uns.get("annot_split")
    if split_label is None and "condition" in adata_obj.obs.columns:
        has_facs = (adata_obj.obs["condition"].astype(str)
                    .str.endswith(("_pos", "_neg")).any())
        split_label = ("FACS sample labels (_pos/_neg)" if has_facs
                       else "the Ptprc transcript gate")
    split_note = (f"Panels split by {split_label}."
                  if split_label else
                  "Panels split by the Ptprc transcript gate.")
    types = sorted(ctype.unique())
    palette = (list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
               + list(plt.cm.tab20c.colors))
    colormap = {t: palette[i % len(palette)] for i, t in enumerate(types)
                if t != "Unassigned"}
    UNASSIGNED_GREY = "#d0d0d0"

    if label_col == "cell_type":
        panel_of = {t: ("CD45-" if t in STRUCTURAL_MARKERS else
                        "CD45+" if t in IMMUNE_MARKERS else None)
                    for t in types}
    else:
        panel_of = {}
        for t in types:
            m = (ctype == t).to_numpy()
            counts = pd.Series(comp.to_numpy()[m]).value_counts()
            panel_of[t] = counts.index[0] if len(counts) else None
    type_panel = ctype.map(panel_of)
    n_un = {w: int(((comp == w) & (ctype == "Unassigned")).sum())
            for w in ("CD45-", "CD45+")}
    n_hidden = {w: int(((comp == w) & (ctype != "Unassigned")
                        & (type_panel != w)).sum())
                for w in ("CD45-", "CD45+")}

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, want, title in zip(axes, ["CD45-", "CD45+"],
                               ["CD45− structural", "CD45+ immune"]):
        m = (comp == want).to_numpy()
        idx_all = np.flatnonzero(m)
        idx_all = idx_all[downsample_idx(len(idx_all), seed=1)]
        panel_center = np.median(coords[idx_all], axis=0)
        panel_span = coords[idx_all].max(axis=0) - coords[idx_all].min(axis=0) + 1e-9
        draw = np.array([(panel_of.get(t) == want) or (t == "Unassigned")
                         for t in ctype.iloc[idx_all]])
        idx = idx_all[draw]
        idx_labels = ctype.iloc[idx].to_numpy()
        is_un = idx_labels == "Unassigned"
        if is_un.any():
            ax.scatter(coords[idx[is_un], 0], coords[idx[is_un], 1],
                       c=UNASSIGNED_GREY, s=6, alpha=0.35, linewidths=0)
        if (~is_un).any():
            idx_col = idx[~is_un]
            ax.scatter(coords[idx_col, 0], coords[idx_col, 1],
                       c=[colormap[t] for t in ctype.iloc[idx_col]],
                       s=6, alpha=0.7, linewidths=0)
        for t in sorted(set(idx_labels) - {"Unassigned"}):
            pts = coords[(comp == want).to_numpy() & (ctype == t).to_numpy()]
            if len(pts) == 0:
                continue
            med = np.median(pts, axis=0)
            direction = med - panel_center
            direction = direction / (np.linalg.norm(direction) + 1e-9)
            lab_pos = med + direction * 0.05 * panel_span
            ax.annotate(t, xy=tuple(med), xytext=tuple(lab_pos),
                        fontsize=8, ha="center", va="center", weight="bold",
                        arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8,
                                        shrinkA=2, shrinkB=2),
                        path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.suptitle("Predicted cell types on Harmony UMAP (paper marker panels)", fontsize=14)
    fig.text(0.5, 0.01,
             f"Grey dots are Unassigned cells ({n_un['CD45-']:,} in CD45−, "
             f"{n_un['CD45+']:,} in CD45+) — not a cell type, so unlabeled. "
             f"Cells hidden by panel separation: {n_hidden['CD45-']} (CD45−), "
             f"{n_hidden['CD45+']} (CD45+). {split_note}",
             ha="center", fontsize=9, color="0.35")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return fig


# ------------------------------------------------------- gene bot helpers
def gene_group_stats(adata_expr, gene, group_labels):
    """Per-group mean log-expression and detection rate for one gene.

    group_labels: array-like aligned to adata_expr cells. Returns a DataFrame
    with one row per group (mean_expr, detection_rate, n_cells).
    """
    col = adata_expr[:, gene].X
    arr = col.toarray().ravel() if hasattr(col, "toarray") else np.asarray(col).ravel()
    df = pd.DataFrame({"group": np.asarray(group_labels), "expr": arr.astype(np.float64)})
    return (df.groupby("group")["expr"]
              .agg(mean_expr="mean",
                   detection_rate=lambda s: float((s > 0).mean()),
                   n_cells="size")
              .reset_index())


def marker_lookup(gene):
    """Which of the paper's marker panels list this gene? → [(panel, cell type)]."""
    hits = []
    for ct, genes in STRUCTURAL_MARKERS.items():
        if gene in genes:
            hits.append(("CD45− structural", ct))
    for ct, genes in IMMUNE_MARKERS.items():
        if gene in genes:
            hits.append(("CD45+ immune", ct))
    return hits


def type_specificity(adata_expr, ctype, markers):
    """For each marker: mean expression inside vs outside a predicted cell type."""
    mask = adata_expr.obs["cell_type"].to_numpy() == ctype
    rows = []
    for mk in markers:
        col = adata_expr[:, mk].X
        arr = col.toarray().ravel() if hasattr(col, "toarray") else np.asarray(col).ravel()
        mi = float(arr[mask].mean()) if mask.any() else 0.0
        mo = float(arr[~mask].mean()) if (~mask).any() else 0.0
        rows.append({"marker": mk, "mean_in_type": round(mi, 3),
                     "mean_elsewhere": round(mo, 3),
                     "fold": round(mi / mo, 2) if mo > 0 else float("inf")})
    return pd.DataFrame(rows).sort_values("fold", ascending=False)


def kruskal_by_condition(adata_expr, gene, max_per_cond=3000, seed=0):
    """Kruskal-Wallis test of gene expression across conditions (downsampled)."""
    from scipy import stats as sstats
    col = adata_expr[:, gene].X
    arr = col.toarray().ravel() if hasattr(col, "toarray") else np.asarray(col).ravel()
    conds = adata_expr.obs["condition"].to_numpy()
    rng = np.random.RandomState(seed)
    groups = []
    for c in sorted(set(conds)):
        v = arr[conds == c]
        if len(v) > max_per_cond:
            v = rng.choice(v, max_per_cond, replace=False)
        groups.append(v)
    if len(groups) < 2:
        return float("nan")
    return float(sstats.kruskal(*groups).pvalue)


def gene_summary_row(adata_expr, gene, annotated):
    """One-row summary of a gene, for side-by-side comparisons."""
    arr = get_logexpr(adata_expr, gene)
    hits = marker_lookup(gene)
    row = {"gene": gene,
           "mean_expr": round(float(arr.mean()), 3),
           "detection_%": round(100 * float((arr > 0).mean()), 1),
           "paper marker for": ", ".join(ct for _, ct in hits) if hits else "—"}
    cond_stats = gene_group_stats(adata_expr, gene,
                                  adata_expr.obs["condition"].to_numpy())
    row["top condition"] = cond_stats.loc[cond_stats["mean_expr"].idxmax(), "group"]
    if annotated and "cell_type" in adata_expr.obs.columns:
        ct_stats = gene_group_stats(adata_expr, gene,
                                    adata_expr.obs["cell_type"].to_numpy())
        row["top cell type"] = ct_stats.loc[ct_stats["mean_expr"].idxmax(), "group"]
    return row


def gene_correlation(adata_expr, genes):
    """Pairwise Pearson correlation of log-expression across all cells."""
    mat = np.column_stack([get_logexpr(adata_expr, g).astype(np.float64)
                           for g in genes])
    return pd.DataFrame(np.corrcoef(mat.T), index=genes, columns=genes).round(2)


def most_representative_type(adata_expr, gene):
    """Cell types ranked by how specifically a gene marks them (fold vs all
    other cells). Needs obs['cell_type'] (run the Cell Types tab first)."""
    stats = gene_group_stats(adata_expr, gene,
                             adata_expr.obs["cell_type"].to_numpy())
    total_n = stats["n_cells"].sum()
    total_sum = (stats["mean_expr"] * stats["n_cells"]).sum()

    def _fold(r):
        rest_n = total_n - r["n_cells"]
        rest_mean = ((total_sum - r["mean_expr"] * r["n_cells"]) / rest_n
                     if rest_n > 0 else 0.0)
        return r["mean_expr"] / rest_mean if rest_mean > 0 else float("inf")

    stats["fold_vs_rest"] = stats.apply(_fold, axis=1)
    return stats.sort_values("fold_vs_rest", ascending=False)


def data_provenance_text(adata_full):
    """One-line answer to 'where do these numbers come from?' — the merged
    dataset (NOT the paper's data) plus the paper's marker panels."""
    n = adata_full.n_obs
    conds = sorted(adata_full.obs["condition"].astype(str).unique())
    if "batch" in adata_full.obs.columns:
        nb = adata_full.obs["batch"].nunique()
        batch_txt = f"{nb} batch(es)"
    else:
        batch_txt = "uploaded batches"
    return (f"Source: YOUR merged dataset — {n:,} cells across {batch_txt}, "
            f"conditions: {', '.join(conds)}. Marker panels: the paper's "
            f"Tables S2–S3 (not the paper's expression data).")


def _http_json(url, payload=None, timeout=30):
    """GET (payload=None) or POST JSON via stdlib urllib only — no new deps."""
    headers = {"User-Agent": "scrna-harmony-app/1.0", "Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def gene_pathways(symbol):
    """Free pathway/GO lookup for one mouse gene via mygene.info (no key).

    Returns (pathway_rows, go_rows, matched_symbol, gene_name). Pathway rows:
    {source, term_id, name} for Reactome / KEGG / WikiPathways. Only the gene
    symbol leaves the session — no expression data is sent anywhere.
    """
    q = urllib.parse.quote(f"symbol:{symbol}")
    url = (f"https://mygene.info/v3/query?q={q}&species=mouse"
           f"&fields=pathway,go,name,symbol&size=10")
    res = _http_json(url)
    hits = res.get("hits", [])
    if not hits:
        return [], [], None, None
    hit = hits[0]
    for h in hits:  # prefer an exact (case-insensitive) symbol match
        if str(h.get("symbol", "")).lower() == symbol.lower():
            hit = h
            break
    pathways = []

    def _as_list(x):
        if x is None:
            return []
        return x if isinstance(x, list) else [x]

    for src in ("reactome", "kegg", "wikipathways"):
        for entry in _as_list((hit.get("pathway", {}) or {}).get(src)):
            pathways.append({"source": src,
                             "term_id": entry.get("id", ""),
                             "name": entry.get("name", "")})
    go_rows = []
    for entry in _as_list((hit.get("go", {}) or {}).get("BP")):
        go_rows.append({"term_id": entry.get("id", ""), "term": entry.get("term", "")})
    return pathways, go_rows, hit.get("symbol"), hit.get("name")


def pathway_enrichment(genes):
    """IPA-style enrichment for a gene list via the free g:Profiler API
    (mouse, Reactome + KEGG + GO biological process, g:SCS threshold 0.05).
    Returns rows sorted by p-value: {source, term_id, name, p_value,
    intersection, term_size}. Raises on network/API failure (the caller shows
    a manual-paste fallback)."""
    payload = {"organism": "mmusculus", "query": list(genes),
               "sources": ["REAC", "KEGG", "GO:BP"],
               "user_threshold": 0.05,
               "significance_threshold_method": "g_SCS"}
    res = _http_json("https://biit.cs.ut.ee/gprofiler/api/gost/profile/", payload,
                     timeout=60)
    rows = []
    for r in res.get("result", []) or []:
        rows.append({"source": r.get("source", ""),
                     "term_id": r.get("native") or r.get("term_id", ""),
                     "name": r.get("name", ""),
                     "p_value": r.get("p_value"),
                     "intersection": r.get("intersection_size"),
                     "term_size": r.get("term_size")})
    rows.sort(key=lambda d: (d["p_value"] is None, d["p_value"]))
    return rows


# ------------------------------------------------------- 1. upload sidebar
st.sidebar.header("1. Upload Data")
st.sidebar.caption("Drag & drop **all** 10x trio files at once — the app reads the condition, "
                   "batch (BC#) and file kind straight from each filename, e.g. "
                   "`H_pos_BC1_matrix.mtx.gz`. GEO-style files "
                   "(`GSM8212886_..._barcodes.tsv.gz`) are recognized too — you'll "
                   "name each sample after upload.")
bulk_files = st.sidebar.file_uploader(
    "Drop all matrix / features / barcodes files here",
    type=["gz", "mtx", "tsv"],
    accept_multiple_files=True,
    help="Filenames must look like <condition>_BC<batch>_<kind> — e.g. "
         "NRG_neg_BC12_features.tsv.gz. Odd suffixes like _matrix.mtx_7_hl5z.gz are fine. "
         "GEO-style names (GSM..._barcodes.tsv.gz) are also recognized and grouped "
         "by sample ID.",
)


def parse_trio_filename(name):
    """Parse '<condition>_BC<batch>_<kind>...' → (condition, 'BC<batch>', kind).

    kind ∈ {'matrix', 'features', 'barcodes'} ('genes' counts as 'features').
    Returns None when the name doesn't match the pattern.
    """
    m = re.match(r"^(.+?)_BC(\d+)_", name)
    if not m:
        return None
    rest = name[m.end():].lower()
    if rest.startswith("matrix"):
        kind = "matrix"
    elif rest.startswith("features") or rest.startswith("genes"):
        kind = "features"
    elif rest.startswith("barcodes"):
        kind = "barcodes"
    else:
        return None
    return m.group(1), f"BC{m.group(2)}", kind


# Known GEO samples (v14): GSM ids from datasets Raphael actually uses, so
# the sidebar name boxes come pre-filled with the real condition names and
# replicates coalesce without typing. Anything not in here keeps its GSM id
# as the pre-fill and still needs a typed name. This is a lookup for known
# datasets, not metadata parsing — SOFT-file auto-naming was declined
# Nov 5, 2026, so no SOFT/paper parsing is involved.
KNOWN_GEO_SAMPLES = {
    # Raslan et al. 2024, GSE264151 (mouse lung, young/aged x sham/bleomycin)
    "GSM8212886": "YoungSham",
    "GSM8212887": "YoungBleo",
    "GSM8212888": "AgedSham",
    "GSM8212889": "AgedSham",
    "GSM8212890": "AgedBleo",
    "GSM8212891": "AgedBleo",
    # Yan et al. 2025, GSE283267 (mouse lung, bleomycin + saline/LNP)
    "GSM8658895": "Saline",
    "GSM8658896": "Saline",
    "GSM8658897": "LNP",
    "GSM8658898": "LNP",
}


def known_geo_name(sample_id):
    """Condition name for a known GEO sample id, else the id itself."""
    return KNOWN_GEO_SAMPLES.get(sample_id.upper(), sample_id)


def parse_geo_filename(name):
    """Fallback parser for GEO-style trio names → (condition, 'BC1', kind).

    GEO downloads look like 'GSM8212886_LG_PT_0510_YS1_barcodes.tsv.gz':
    a sample prefix, then the kind word. The condition becomes the sample
    ID when the prefix starts with GSM<digits> (e.g. 'GSM8212886'), else
    the whole prefix — the app asks the user to rename these to real
    condition names after upload. Batch is always BC1: one GEO sample is
    one batch. kind ∈ {'matrix', 'features', 'barcodes'} ('genes' counts
    as 'features'). Returns None when the name doesn't match.
    """
    m = re.match(r"^(.+)_(barcodes|features|genes|matrix)\.(mtx|tsv)(\.gz)?$",
                 name, re.IGNORECASE)
    if not m:
        return None
    sample, kind_word = m.group(1), m.group(2).lower()
    if kind_word == "matrix":
        kind = "matrix"
    elif kind_word in ("features", "genes"):
        kind = "features"
    else:
        kind = "barcodes"
    gsm = re.match(r"^(GSM\d+)", sample, re.IGNORECASE)
    condition = gsm.group(1) if gsm else sample
    return condition, "BC1", kind


def coalesce_conditions(conditions_data, renames):
    """Apply sample renames and merge entries that end up sharing a label.

    Two GEO samples renamed to the same condition (e.g. GSM8212888 and
    GSM8212889 both → 'AgedSham') become ONE condition with two batches,
    exactly like two _BC<n> trios under one strict condition. Batch ids
    are kept unique inside each merged condition: fallback trios all start
    as BC1, so a clashing one takes the smallest free BC<n>. Strict batch
    ids are never renumbered — renamed samples are added after the
    untouched ones, so their ids are the ones that move.
    """
    merged, order = {}, []

    def _add(label, batches, batch_ids):
        if label not in merged:
            merged[label] = {"label": label, "batches": [], "batch_ids": []}
            order.append(label)
        for files, bid in zip(batches, batch_ids):
            if bid in merged[label]["batch_ids"]:
                n = 2
                while f"BC{n}" in merged[label]["batch_ids"]:
                    n += 1
                bid = f"BC{n}"
            merged[label]["batches"].append(files)
            merged[label]["batch_ids"].append(bid)

    for c in conditions_data:
        if c["label"] not in renames:
            _add(c["label"], c["batches"], c["batch_ids"])
    for c in conditions_data:
        if c["label"] in renames:
            _add(renames[c["label"]], c["batches"], c["batch_ids"])
    return [merged[label] for label in order]


trios = {}          # (condition, batch_id) -> {"matrix": f, "features": f, "barcodes": f}
unrecognized = []   # filenames that didn't match either pattern
duplicates = []     # extra files for an already-filled trio slot
fallback_conditions = set()  # conditions that came from GEO-style names
for f in bulk_files or []:
    parsed = parse_trio_filename(f.name)
    from_fallback = False
    if parsed is None:
        parsed = parse_geo_filename(f.name)
        from_fallback = parsed is not None
    if parsed is None:
        unrecognized.append(f.name)
        continue
    cond, batch_id, kind = parsed
    if from_fallback:
        fallback_conditions.add(cond)
    slot = trios.setdefault((cond, batch_id), {})
    if kind in slot:
        duplicates.append(f.name)
    else:
        slot[kind] = f

# group complete trios by condition; batches ordered by BC number
by_condition = defaultdict(list)
for (cond, batch_id), files in trios.items():
    if set(files) == {"matrix", "features", "barcodes"}:
        by_condition[cond].append((int(batch_id[2:]), batch_id, files))
conditions_data = []  # [{"label", "batches": [{mtx, feat, barcodes}], "batch_ids": [...]}]
for cond in sorted(by_condition):
    entries = sorted(by_condition[cond])
    conditions_data.append({
        "label": cond,
        "batches": [{"mtx": e[2]["matrix"], "feat": e[2]["features"],
                     "barcodes": e[2]["barcodes"]} for e in entries],
        "batch_ids": [e[1] for e in entries],
    })

incomplete = {k: v for k, v in trios.items()
              if set(v) != {"matrix", "features", "barcodes"}}

if bulk_files:
    if fallback_conditions:
        with st.sidebar.expander("✏️ Name these samples"):
            st.caption("These files came from GEO-style names, so the app used the "
                       "sample ID as the condition name. Type the real condition "
                       "name for each sample (e.g. YoungSham) — it is used "
                       "everywhere downstream, including the merge. Samples given "
                       "the same name become one condition with one batch each.")
            known = [c for c in fallback_conditions
                     if known_geo_name(c) != c]
            if known:
                st.caption(f"Recognized {len(known)} sample(s) from a known "
                           "dataset — names pre-filled below; edit if wrong.")
            renames = {}
            for cond in sorted(fallback_conditions):
                new_label = st.text_input(f"{cond}",
                                          value=known_geo_name(cond),
                                          key=f"rename_{cond}").strip()
                if new_label and new_label != cond:
                    renames[cond] = new_label
            if renames:
                conditions_data = coalesce_conditions(conditions_data, renames)
    st.sidebar.markdown("**Detected:**")
    for c in conditions_data:
        st.sidebar.markdown(f"✅ `{c['label']}` — {len(c['batches'])} batch(es): "
                            f"{', '.join(c['batch_ids'])}")
    for (cond, batch_id) in sorted(incomplete):
        have = set(incomplete[(cond, batch_id)])
        need = [k for k in ("matrix", "features", "barcodes") if k not in have]
        st.sidebar.markdown(f"⚠️ `{cond}_{batch_id}` — missing: {', '.join(need)}")
    if unrecognized:
        with st.sidebar.expander(f"❓ {len(unrecognized)} unrecognized file(s)"):
            st.write(unrecognized)
            st.caption("Expected pattern: `<condition>_BC<batch>_<kind>`, e.g. "
                       "`H_pos_BC1_matrix.mtx.gz`.")
    if duplicates:
        with st.sidebar.expander(f"♻️ {len(duplicates)} duplicate file(s) ignored"):
            st.write(duplicates)

labels = [c["label"] for c in conditions_data]
all_uploaded = (len(conditions_data) >= 2 and not incomplete and not unrecognized
                and len(set(labels)) == len(labels))
if bulk_files and len(set(labels)) != len(labels):
    st.sidebar.warning("Two samples share a condition name — give each one a "
                       "unique name above.")
if bulk_files and not all_uploaded:
    st.sidebar.warning("Fix the flagged files above — every trio needs its matrix, "
                       "features and barcodes before merging.")


# ------------------------------------------------------------- 2. pipeline
harmony_vars = st.sidebar.multiselect(
    "Harmony should correct for…",
    options=["batch", "condition"],
    default=["batch"],
    help="Correcting technical batches (BC1, BC5, …) is the safe default. Also correcting "
         "'condition' would force biologically distinct groups — e.g. CD45+ vs CD45− — to mix, "
         "which usually destroys the structure you want to read.",
)

skip_raw_umap = st.sidebar.checkbox(
    "Skip the pre-Harmony UMAP (faster run)",
    value=False,
    help="Skips the uncorrected (raw PCA) neighbors + UMAP pass — saves about a "
         "minute on ~52k cells. The Before/After tab will show only the Harmony UMAP.",
)

if st.sidebar.button("🚀 Merge & Run Harmony Integration", disabled=not all_uploaded):
    if not harmony_vars:
        st.error("Select at least one variable for Harmony to correct.")
        st.stop()
    st.info("Loading batches, merging within conditions, and processing...")
    cond_adatas = []
    cond_labels = []
    for c in conditions_data:
        cond_name = c["label"]
        batch_adatas = []
        for files, batch_id in zip(c["batches"], c["batch_ids"]):
            with tempfile.TemporaryDirectory() as temp_dir:
                feat_filename = "genes.tsv.gz" if "genes" in files["feat"].name else "features.tsv.gz"
                save_as_gz(files["mtx"], os.path.join(temp_dir, "matrix.mtx.gz"))
                save_as_gz(files["feat"], os.path.join(temp_dir, feat_filename))
                save_as_gz(files["barcodes"], os.path.join(temp_dir, "barcodes.tsv.gz"))
                b_adata = sc.read_10x_mtx(temp_dir, var_names="gene_symbols", make_unique=True, cache=False)
                b_adata.obs["batch"] = f"{cond_name}_{batch_id}"
                batch_adatas.append(b_adata)
        cond_adata = (ad.concat(batch_adatas, join="outer", index_unique="-")
                      if len(batch_adatas) > 1 else batch_adatas[0])
        cond_adatas.append(cond_adata)
        cond_labels.append(cond_name)

    merged = ad.concat(cond_adatas, label="condition", keys=cond_labels, index_unique="-")
    n_batches = sum(len(c["batches"]) for c in conditions_data)
    st.success(f"Merged {n_batches} batches → {len(cond_labels)} conditions — "
               f"**{merged.n_obs:,}** cells × **{merged.n_vars:,}** genes")

    with st.spinner("QC → normalize → HVG → PCA → Harmony..."):
        # mitochondrial QC flag (mouse 'mt-' or human 'MT-')
        merged.var["mt"] = merged.var_names.str.startswith(("mt-", "MT-"))

        # keep raw integer counts; X stays sparse float32 (no dense float64 blow-up)
        merged.layers["counts"] = merged.X.copy()

        sc.pp.calculate_qc_metrics(merged, qc_vars=["mt"], inplace=True)
        sc.pp.normalize_total(merged, target_sum=1e4)
        sc.pp.log1p(merged)  # X is now the log-normalized matrix used for gene overlays
        sc.pp.highly_variable_genes(merged, min_mean=0.0125, max_mean=3, min_disp=0.5,
                                    batch_key="condition")
        n_hvg = int(merged.var["highly_variable"].sum())

        adata_hvg = merged[:, merged.var["highly_variable"]].copy()
        sc.pp.scale(adata_hvg, max_value=10)
        sc.pp.pca(adata_hvg, svd_solver="arpack")

        # Pre-Harmony (raw PCA) neighbors + UMAP — skipped when the sidebar
        # "Skip the pre-Harmony UMAP" box is checked; only the Harmony UMAP
        # is needed downstream, so this pass is purely the Before/After view.
        if not skip_raw_umap:
            sc.pp.neighbors(adata_hvg, use_rep="X_pca", key_added="neighbors_raw")
            sc.tl.umap(adata_hvg, neighbors_key="neighbors_raw")
            adata_hvg.obsm["X_umap_raw"] = adata_hvg.obsm["X_umap"].copy()

        ho = hm.run_harmony(
            data_mat=np.asarray(adata_hvg.obsm["X_pca"]),
            meta_data=adata_hvg.obs,
            vars_use=harmony_vars,
            # Seed for Harmony (v15, explicit on purpose): the default is
            # already 0, so this changes nothing by itself — it documents
            # the reproducibility contract. Verified headless: two default
            # calls give bit-identical Z_corr, a different seed moves it
            # (see test_harmony_seed.py). Re-runs still match only when the
            # inputs are unchanged (threshold slider, Harmony variables).
            random_state=0,
        )
        z_corr = ho.Z_corr
        if z_corr.shape[0] != adata_hvg.n_obs:
            z_corr = z_corr.T
        adata_hvg.obsm["X_pca_harmony"] = z_corr

        sc.pp.neighbors(adata_hvg, use_rep="X_pca_harmony", key_added="neighbors_harmony")
        sc.tl.umap(adata_hvg, neighbors_key="neighbors_harmony")
        adata_hvg.obsm["X_umap_harmony"] = adata_hvg.obsm["X_umap"].copy()

    st.success(f"Harmony integration done on **{n_hvg:,}** highly variable genes.")
    st.session_state["adata_full"] = merged     # log-normalized, all genes (for expression)
    st.session_state["adata_hvg"] = adata_hvg   # embeddings + Harmony


# ================================================================ 3. results
if st.session_state["adata_full"] is None:
    st.info("Drop all trio files in the sidebar, then click **Merge & Run Harmony Integration**.")
    st.stop()

adata_full = st.session_state["adata_full"]
adata = st.session_state["adata_hvg"]

# ------------------------------------------------------- 3b. dataset fingerprint
fp = dataset_fingerprint(adata_full)
st.subheader("🔎 Dataset fingerprint (auto-detected)")
qc = fp["qc"]
qc_line = f"**{qc['n_cells']:,}** cells × **{qc['n_genes']:,}** genes"
if "median_genes_per_cell" in qc:
    qc_line += f" · median **{qc['median_genes_per_cell']:.0f}** genes/cell"
if "median_pct_mt" in qc:
    qc_line += f" · median **{qc['median_pct_mt']:.1f}%** mitochondrial"
st.write(f"Organism: **{fp['organism']}** · Sample layout: **{fp['layout']}** · "
         f"Conditions: {', '.join(fp['conditions'])} · {qc_line}")
if fp["organism"] == "human":
    st.warning("These marker panels use mouse gene symbols — on human data most panels "
               "will show 0% present below, and annotation will be mostly Unassigned. "
               "That is the fingerprint telling you the panels don't fit this dataset, "
               "not a bug in the run.")
elif fp["organism"] == "unclear":
    st.warning("Organism unclear from gene symbols (no Ptprc/PTPRC or mt-/MT- signal) — "
               "check the panel health table below before trusting annotation.")
if fp["batch_cd45_detection"]:
    det = fp["batch_cd45_detection"]
    st.caption("CD45-gene detection per batch: " +
               ", ".join(f"{b} {v:.0%}" for b, v in det.items()) +
               (" — the wide spread across batches is the sorted-fraction signature."
                if fp["layout"] == "sorted fractions" else
                " — no strong sorted/unsorted split across batches."))
if fp["layout"] == "sorted fractions":
    st.caption("Sorted fractions detected — the annotation split in the sidebar "
               "can use these FACS labels instead of the Ptprc gate, so dropout "
               "cells land on the panels they belong to.")
ph = fp["panel_health"]
weak = ph[(ph["pct_present"] < PANEL_ABSENT_PCT) |
          (ph["mean_detection"] < PANEL_LOW_DET)]
with st.expander("Panel health in this dataset"):
    st.write("For each paper panel: how many of its genes are present in this data, and "
             "how often the present genes are detected. Panels flagged below are the ones "
             "most likely to misbehave on this dataset — a panel whose genes are absent "
             "or barely detected cannot support a confident call.")
    if len(weak):
        st.write("⚠️ Weak panels here: " +
                 ", ".join(f"{r.cell_type} ({r.genes_present}/{r.panel_genes} genes, "
                           f"{r.mean_detection:.1%} detected)"
                           for r in weak.itertuples()))
    else:
        st.write("✅ All panels have good support in this dataset.")
    st.dataframe(ph, use_container_width=True, hide_index=True)

# ------------------------------------------------------- 4. CD45 gating (sidebar)
st.sidebar.header("2. CD45 Gating")
cd45_query = st.sidebar.text_input(
    "CD45 gene symbol", value=fp["cd45_default"],
    help="Auto-detected from your data (Ptprc for mouse, PTPRC for human) — change it if needed.",
)
cd45_gene = find_gene(adata_full, cd45_query)
if cd45_gene is None:
    st.sidebar.error(f"'{cd45_query}' not found in the data. Check the gene symbol.")
    cd45_expr, cd45_thr = None, None
else:
    if cd45_gene != cd45_query.strip():
        st.sidebar.caption(f"Matched gene: **{cd45_gene}**")
    cd45_expr = get_logexpr(adata_full, cd45_gene)
    nz = cd45_expr[cd45_expr > 0]
    default_thr = float(np.round(np.median(nz), 2)) if len(nz) else 0.5
    max_thr = max(float(np.round(cd45_expr.max(), 2)), 0.05)
    cd45_thr = st.sidebar.slider(
        "CD45⁺ threshold (log1p expression)", 0.0, max_thr,
        min(default_thr, max_thr), 0.05,
        help="Cells at or above this Ptprc level are labeled CD45⁺.",
    )
    labels = np.where(cd45_expr >= cd45_thr, "CD45+", "CD45-")
    adata.obs["cd45_status"] = labels
    adata_full.obs["cd45_status"] = labels
    n_pos = int((labels == "CD45+").sum())
    st.sidebar.caption(f"CD45⁺: **{n_pos:,}** / {len(labels):,} cells ({100 * n_pos / len(labels):.1f}%)")

gated = cd45_expr is not None
compartment = st.sidebar.radio(
    "Plot compartment",
    ["All cells", "CD45+ only", "CD45- only"],
    disabled=not gated,
    help="Filters every UMAP below to one CD45 compartment — like Fig. 1B of the paper.",
)

# ------------------------------------------------------- 4b. annotation split (v11)
# The transcript gate above still drives the display (gating tab + plot
# filter). Cell-type annotation, smoothing, and the labeled UMAP use
# annot_status instead: the FACS sort labels when the condition names carry
# them, else the transcript gate. The sort cannot drop out, so Ptprc-dropout
# cells land on the immune panels they belong to instead of Unassigned.
facs_list = (facs_status_from_conditions(
    adata_full.obs["condition"].astype(str).to_numpy())
    if gated else [])
facs_available = gated and any(f is not None for f in facs_list)
if facs_available:
    split_mode = st.sidebar.radio(
        "Cell-type annotation split",
        ["FACS sample labels (_pos/_neg)", "Ptprc transcript gate (slider)"],
        help="FACS labels are the physical sort and cannot drop out; the "
             "transcript gate is expression-based, so dropout cells land on "
             "the wrong side. Unsorted data (no _pos/_neg names) uses the gate.",
    )
    use_facs = split_mode.startswith("FACS")
    split_mode_label = ("FACS sample labels" if use_facs
                        else "Ptprc transcript gate")
else:
    use_facs = False
    split_mode_label = "Ptprc transcript gate"
    if gated:
        st.sidebar.caption("No _pos/_neg labels in condition names — annotation "
                           "uses the Ptprc gate.")
if gated:
    if use_facs:
        annot_labels = np.array([f if f is not None else g
                                 for f, g in zip(facs_list, labels)])
    else:
        annot_labels = labels
    adata.obs["annot_status"] = annot_labels
    adata_full.obs["annot_status"] = annot_labels
    # Record the split actually used, so the UMAP caption can say so: the old
    # caption keyed off the annot_status column existing, which is true even
    # when it holds gate values (no _pos/_neg names) — it wrongly said FACS
    # on unsorted data like Raslan (fixed Nov 12, 2026).
    adata.uns["annot_split"] = ("FACS sample labels (_pos/_neg)" if use_facs
                                else "the Ptprc transcript gate")
    adata_full.uns["annot_split"] = adata.uns["annot_split"]
    n_annot_pos = int((annot_labels == "CD45+").sum())
    st.sidebar.caption(f"Annotation compartments: **{n_annot_pos:,}** CD45+ / "
                       f"**{len(annot_labels) - n_annot_pos:,}** CD45− "
                       f"({split_mode_label}).")

if gated and compartment != "All cells":
    want = "CD45+" if compartment == "CD45+ only" else "CD45-"
    keep = np.flatnonzero(adata.obs["cd45_status"].to_numpy() == want)
else:
    keep = np.arange(adata.n_obs)
sel = keep[downsample_idx(len(keep))]


def umap_df(obsm_key):
    df = pd.DataFrame(adata.obsm[obsm_key][sel], columns=["UMAP1", "UMAP2"])
    df["condition"] = adata.obs["condition"].to_numpy()[sel]
    df["cd45_status"] = adata.obs["cd45_status"].to_numpy()[sel] if gated else "not gated"
    return df


st.markdown("---")
st.header("📊 Integration Results")
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🗺️ Before vs After Harmony",
    "🧫 CD45 Gating",
    "🎯 Gene Expression",
    "📈 QC Metrics",
    "📁 Merged Metadata",
    "🏷️ Cell Types",
    "🤖 Gene Bot",
])

with tab1:
    st.subheader("UMAPs colored by condition or CD45 status")
    color_by = st.selectbox("Color by", ["condition"] + (["cd45_status"] if gated else []))
    df_h = umap_df("X_umap_harmony")
    if "X_umap_raw" in adata.obsm:
        c1, c2 = st.columns(2)
        df_r = umap_df("X_umap_raw")
        c1.plotly_chart(px.scatter(df_r, x="UMAP1", y="UMAP2", color=color_by, opacity=0.6,
                                   title="Uncorrected (raw PCA)"), use_container_width=True,
                        key="tab1_umap_raw")
        c2.plotly_chart(px.scatter(df_h, x="UMAP1", y="UMAP2", color=color_by, opacity=0.6,
                                   title="Harmony integrated"), use_container_width=True,
                        key="tab1_umap_harmony")
    else:
        st.plotly_chart(px.scatter(df_h, x="UMAP1", y="UMAP2", color=color_by, opacity=0.6,
                                   title="Harmony integrated"), use_container_width=True,
                        key="tab1_umap_harmony")
        st.caption("Uncorrected UMAP skipped for speed — uncheck "
                   "'Skip the pre-Harmony UMAP' in the sidebar and re-run to see it.")
    st.caption(f"Showing {len(sel):,} of {len(keep):,} cells in this compartment "
               f"(downsampled past {MAX_PLOT_POINTS:,}).")

with tab2:
    if not gated:
        st.warning("Gate CD45 in the sidebar first.")
    else:
        st.subheader(f"CD45⁺ / CD45⁻ split via {cd45_gene} (threshold {cd45_thr})")
        frac = (pd.crosstab(adata.obs["condition"], adata.obs["cd45_status"], normalize="index")
                  .reset_index().melt(id_vars="condition", var_name="CD45", value_name="fraction"))
        st.plotly_chart(px.bar(frac, x="condition", y="fraction", color="CD45",
                               barmode="stack", title="CD45⁺ fraction per condition"),
                        use_container_width=True, key="tab2_cd45_frac")
        st.dataframe(pd.crosstab(adata.obs["condition"], adata.obs["cd45_status"])
                       .rename_axis(index="condition", columns="CD45 status"))
        vdf = pd.DataFrame({"condition": adata_full.obs["condition"].to_numpy(),
                            "log1p expression": cd45_expr})
        figv = px.violin(vdf, x="condition", y="log1p expression", color="condition",
                         box=True, points=False, title=f"{cd45_gene} expression by condition")
        figv.add_hline(y=cd45_thr, line_dash="dash", annotation_text=f"CD45⁺ ≥ {cd45_thr}")
        st.plotly_chart(figv, use_container_width=True, key="tab2_cd45_violin")

with tab3:
    st.subheader("Overlay any gene on the UMAPs")
    gquery = st.text_input("Gene symbol", value="Nrg1",
                           help="Case-insensitive. Try Il13, Ccl28, S100a8, Foxp3, Cd3e…")
    g = find_gene(adata_full, gquery)
    if g is None:
        st.warning(f"'{gquery}' not found in the data.")
    else:
        if g != gquery.strip():
            st.caption(f"Matched gene: **{g}**")
        gexpr = get_logexpr(adata_full, g)[sel]
        df_h = umap_df("X_umap_harmony")
        df_h[g] = gexpr
        if "X_umap_raw" in adata.obsm:
            e1, e2 = st.columns(2)
            df_r = umap_df("X_umap_raw")
            df_r[g] = gexpr
            e1.plotly_chart(px.scatter(df_r, x="UMAP1", y="UMAP2", color=g,
                                       color_continuous_scale="Viridis", opacity=0.7,
                                       title=f"{g} — uncorrected"), use_container_width=True,
                            key="tab3_gene_raw")
            e2.plotly_chart(px.scatter(df_h, x="UMAP1", y="UMAP2", color=g,
                                       color_continuous_scale="Viridis", opacity=0.7,
                                       title=f"{g} — Harmony"), use_container_width=True,
                            key="tab3_gene_harmony")
        else:
            st.plotly_chart(px.scatter(df_h, x="UMAP1", y="UMAP2", color=g,
                                       color_continuous_scale="Viridis", opacity=0.7,
                                       title=f"{g} — Harmony"), use_container_width=True,
                            key="tab3_gene_harmony")
            st.caption("Uncorrected UMAP skipped for speed — uncheck "
                       "'Skip the pre-Harmony UMAP' in the sidebar and re-run to see it.")
        gv = pd.DataFrame({"condition": adata_full.obs["condition"].to_numpy()[sel],
                           "log1p expression": gexpr})
        st.plotly_chart(px.violin(gv, x="condition", y="log1p expression", color="condition",
                                  box=True, points=False,
                                  title=f"{g} expression by condition (plotted cells)"),
                        use_container_width=True, key="tab3_gene_violin")

with tab4:
    st.subheader("QC metrics by condition (all cells, pre-filter)")
    qc_cols = [c for c in ["total_counts", "n_genes_by_counts", "pct_counts_mt"]
               if c in adata_full.obs.columns]
    for qc in qc_cols:
        fig = px.box(adata_full.obs, x="condition", y=qc, color="condition",
                     points="outliers", title=qc.replace("_", " "))
        st.plotly_chart(fig, use_container_width=True, key=f"tab4_qc_{qc}")

with tab5:
    st.subheader("Combined cell metadata (`obs`)")
    obs_display = adata.obs.copy()
    num = obs_display.select_dtypes(include=[np.number]).columns
    obs_display[num] = obs_display[num].round(4)
    st.dataframe(obs_display)
    st.download_button("⬇️ Download merged metadata (CSV)",
                       adata.obs.to_csv(index=True).encode("utf-8"),
                       file_name="merged_obs.csv", mime="text/csv")

with tab6:
    st.subheader("Automatic cell type annotation (paper marker panels)")
    st.write(
        "Each cell is scored with `sc.tl.score_genes` against the canonical marker panels from "
        "the paper (Tables S2–S3) — CD45⁻ cells against the 14 structural types, CD45⁺ cells against "
        "the 18 immune types — and takes its top-scoring type (score ≤ 0 → *Unassigned*). Small "
        "panels (≤3 genes) must have at least 2 of their genes detected in a cell before they can "
        "claim it, so a single stray gene can't impersonate a whole cell type. Labels are "
        "then smoothed by majority vote within Leiden clusters on the Harmony embedding. This is a "
        "best-match approximation: the paper's labels were expert-curated, so treat rare or "
        "transitional populations with healthy skepticism. The v9 smoothing rule additionally "
        "anchors confident per-cell calls — a cell with a strong, clear-margin call keeps its "
        "label no matter the cluster vote — which is what protects minority types that share a "
        "cluster with a dominant neighbor. The v8 strict-majority rule is still available below."
    )
    with st.expander("Marker panels used (from the paper)"):
        rows = ([{"Compartment": "CD45−", "Cell type": ct, "Markers": ", ".join(g)}
                 for ct, g in STRUCTURAL_MARKERS.items()] +
                [{"Compartment": "CD45+", "Cell type": ct, "Markers": ", ".join(g)}
                 for ct, g in IMMUNE_MARKERS.items()])
        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                     hide_index=True)
    st.caption(f"Annotation compartments come from: **{split_mode_label}** "
               f"(set in the sidebar). The Ptprc slider still drives the display "
               f"gate in the other tabs.")

    if not gated:
        st.warning("Gate CD45 in the sidebar first — annotation is compartment-aware.")
    else:
        smooth_mode = st.radio(
            "Smoothing rule",
            ["Confidence-anchored (v9, recommended)", "Strict majority (v8)"],
            horizontal=True,
            help="v9: cells with a strong, clear-margin per-cell call keep their label "
                 "regardless of the cluster vote; only ambiguous cells are smoothed. "
                 "v8: the strict-majority vote from the previous version, unchanged.",
        )
        if st.button("🏷️ Run cell type annotation"):
            status = st.empty()
            prog = st.progress(0)
            total_steps = len(STRUCTURAL_MARKERS) + len(IMMUNE_MARKERS)
            done = [0]

            def _cb():
                done[0] += 1
                prog.progress(min(done[0] / total_steps, 1.0))

            status.info("Scoring marker panels on log-normalized expression…")
            annot_col = ("annot_status" if "annot_status" in adata_full.obs.columns
                         else "cd45_status")
            status_series = pd.Series(adata_full.obs[annot_col].to_numpy(),
                                      index=adata_full.obs_names)
            raw_pred, conf = predict_cell_types(adata_full, status_series, _cb,
                                                return_confidence=True)
            has_leiden = _leiden_flavor() is not None
            if has_leiden:
                status.info("Smoothing labels within Leiden clusters (Harmony space)…")
                if smooth_mode.startswith("Confidence"):
                    anchors = ((conf["top_score"] >= ANCHOR_TOP_MIN) &
                               (conf["margin"] >= ANCHOR_MARGIN_MIN) &
                               (raw_pred != "Unassigned"))
                    final = smooth_by_leiden(adata, raw_pred, anchors=anchors)
                    n_anch = int(anchors.sum())
                else:
                    final = smooth_by_leiden(adata, raw_pred)
                    n_anch = 0
            else:
                st.warning("Neither `igraph` nor `leidenalg` is installed — using per-cell "
                           "labels without cluster smoothing. Add `igraph` to the Colab pip "
                           "install for the full version.")
                final = raw_pred
                n_anch = 0
            adata_full.obs["cell_type"] = final.to_numpy()
            adata.obs["cell_type"] = final.to_numpy()
            st.session_state["ct_thr_used"] = cd45_thr
            st.session_state["ct_split_used"] = split_mode_label
            prog.empty()
            status.empty()
            n_un = int((final == "Unassigned").sum())
            st.success(f"Annotated **{(len(final) - n_un):,}** of {len(final):,} cells "
                       f"({n_un:,} unassigned).")
            if n_anch:
                st.caption(f"{n_anch:,} cells had confident per-cell calls and kept their "
                           f"label regardless of the cluster vote (confidence anchors).")

    if "cell_type" in adata_full.obs.columns:
        split_changed = (st.session_state.get("ct_split_used") not in
                         (None, split_mode_label))
        thr_changed = (split_mode_label.startswith("Ptprc") and gated and
                       st.session_state.get("ct_thr_used") != cd45_thr)
        if split_changed or thr_changed:
            st.warning("The annotation split/gate changed since annotation ran — re-run "
                       "annotation so the compartments stay consistent.")
        has_manual = "cell_type_manual" in adata_full.obs.columns
        label_src = st.radio("Labels to display", ["Paper-panel labels", "My manual labels"],
                             horizontal=True, key="label_src", disabled=not has_manual,
                             help="Manual labels come from the discovery section below.")
        label_col = ("cell_type_manual" if label_src == "My manual labels" and has_manual
                     else "cell_type")
        st.subheader("Paper-style annotated UMAP (Harmony)")
        st.pyplot(paper_style_umap(adata, label_col))
        st.caption("Labels sit at each type's median UMAP position, as in Fig. 1C of the paper. "
                   "Grey dots are Unassigned cells, not a type.")
        st.markdown("---")
        st.subheader("❓ What is 'Unassigned' — and what are those cells?")
        st.write(
            "Unassigned is not a cell type — it means no paper panel matched the cell "
            "confidently. That happens when (1) the cell's best panel score is ≤ 0 "
            "(its panel genes are expressed at or below background), (2) a small "
            "panel (≤3 genes) couldn't claim it because fewer than 2 of its genes "
            "were detected in the cell, or (3) smoothing left it unmatched because "
            "no cluster majority claimed it. It concentrates where detection is "
            "sparse. The button below characterizes those cells from the data "
            "itself — top marker genes, which conditions they come from, how "
            "complex they are, and which panel they came closest to — so you can "
            "judge whether they are a real population the paper's panels don't "
            "cover, low-detection cells, or a transitional state."
        )
        if st.button("🔍 Characterize Unassigned cells"):
            ustatus = st.empty()
            ustatus.info("Characterizing Unassigned cells (markers + panel scores)… "
                         "takes up to a minute on the full data.")
            un_col = ("annot_status" if "annot_status" in adata_full.obs.columns
                      else "cd45_status")
            for want, markers in [("CD45-", STRUCTURAL_MARKERS),
                                  ("CD45+", IMMUNE_MARKERS)]:
                m = (adata_full.obs[un_col].to_numpy() == want)
                if not m.any():
                    continue
                sub = adata_full[m].copy()
                is_un = (sub.obs["cell_type"].to_numpy() == "Unassigned")
                n_un = int(is_un.sum())
                if n_un < 30:
                    st.write(f"**{want}:** only {n_un} Unassigned cells — too few to "
                             f"characterize.")
                    continue
                st.write(f"**{want}: {n_un:,} Unassigned cells "
                         f"({100 * n_un / len(sub):.1f}% of the compartment)** — "
                         f"conditions: " +
                         ", ".join(f"{k} {v:.0%}" for k, v in
                                   pd.Series(sub.obs["condition"].to_numpy()[is_un])
                                   .value_counts(normalize=True).items()))
                xsub = sub.X
                det = np.asarray((xsub > 0).sum(axis=1)).ravel()
                st.write(f"Median detected genes: Unassigned **{np.median(det[is_un]):.0f}** "
                         f"vs assigned **{np.median(det[~is_un]):.0f}** — a big gap "
                         f"points to low-detection cells rather than a new type.")
                sub.obs["__un_group"] = np.where(is_un, "Unassigned", "Assigned")
                try:
                    sc.tl.rank_genes_groups(sub, groupby="__un_group",
                                            method="wilcoxon", n_genes=10)
                    dfm = sc.get.rank_genes_groups_df(sub, group="Unassigned")
                    st.write("Top marker genes of Unassigned cells "
                             "(vs assigned cells in the same compartment):")
                    st.dataframe(dfm[["names", "scores", "logfoldchanges", "pvals_adj"]]
                                 .head(10), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.warning(f"Marker computation failed for {want}: {exc}")
                s, sup, sizes = score_marker_sets(sub, markers)
                conf_u = cell_confidence(s, sup, sizes)
                best = s.idxmax(axis=1).to_numpy()
                best_score = conf_u["top_score"].to_numpy()
                bu, bs = best[is_un], best_score[is_un]
                top_panel = pd.Series(bu).value_counts()
                st.write(f"Closest panel: **{top_panel.index[0]}** "
                         f"({top_panel.iloc[0]} of {n_un} cells); mean best score "
                         f"**{bs.mean():.2f}** (≤ 0 by definition — near 0 means "
                         f"almost that type, very negative means no resemblance); "
                         f"{100 * (bs > -0.2).mean():.0f}% are near-misses "
                         f"(best score above −0.2).")
            ustatus.empty()
        st.subheader("Cell type composition per condition")
        comp = (pd.crosstab(adata.obs["condition"], adata.obs[label_col], normalize="index")
                  .reset_index().melt(id_vars="condition", var_name="cell type",
                                      value_name="fraction"))
        st.plotly_chart(px.bar(comp, x="condition", y="fraction", color="cell type",
                               barmode="stack",
                               title="Predicted cell type fraction per condition"),
                        use_container_width=True, key="tab6_ct_comp")
        with st.expander("Cell counts: condition × cell type"):
            st.dataframe(pd.crosstab(adata.obs["condition"], adata.obs[label_col]))
        st.caption("`cell_type` is included in the metadata CSV download (📁 Merged Metadata tab).")
        if has_manual:
            st.caption("`cell_type_manual` holds your hand labels (also in the CSV).")

    st.markdown("---")
    st.subheader("🔍 Cluster discovery & manual labels")
    st.write(
        "Let the data speak first: Leiden-cluster the Harmony embedding, inspect each "
        "cluster's top marker genes, then name them. The app scores every cluster's "
        "markers against the paper panels and auto-names the confident ones — the rest "
        "are pre-filled with their best guess for a quick review. Use the selector "
        "above to display your labels on the UMAP."
    )
    dcol1, dcol2 = st.columns(2)
    disc_res = dcol1.slider("Leiden resolution", 0.2, 1.5, 0.6, 0.1,
                            help="Higher values give more, smaller clusters.",
                            key="disc_res")
    disc_topn = dcol2.slider("Top genes per cluster", 3, 10, 5, key="disc_topn")

    if st.button("🔍 Discover clusters & marker genes", key="disc_run"):
        with st.spinner("Clustering on the Harmony embedding and finding marker genes "
                        "(a couple of minutes on full data)…"):
            sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca_harmony",
                            key_added="neighbors_disc")
            sc.tl.leiden(adata, resolution=disc_res, neighbors_key="neighbors_disc",
                         key_added="leiden_disc", random_state=0,
                         flavor=_leiden_flavor() or "leidenalg")
            adata.obs["leiden_disc"] = adata.obs["leiden_disc"].astype(str)
            adata_full.obs["leiden_disc"] = adata.obs["leiden_disc"].to_numpy()
            sc.tl.rank_genes_groups(adata_full, groupby="leiden_disc", method="t-test",
                                    key_added="rank_disc")
            if "cell_type" in adata.obs.columns:
                sugg = (adata.obs.groupby("leiden_disc")["cell_type"]
                        .agg(lambda s: s.mode().iloc[0] if len(s) else "Unassigned"))
            else:
                sugg = pd.Series({c: f"Cluster {c}"
                                  for c in adata.obs["leiden_disc"].unique()})
            # v13: score each cluster's mean profile against the panels and
            # let confident clusters override the mode suggestion. Works even
            # before annotation (no cell_type needed).
            status_col = ("annot_status" if "annot_status" in adata.obs.columns
                          else "cd45_status" if "cd45_status" in adata.obs.columns
                          else None)
            status = (adata.obs[status_col] if status_col
                      else pd.Series(["other"] * adata.n_obs, index=adata.obs_names))
            cell_lab = (adata.obs["cell_type"] if "cell_type" in adata.obs.columns else None)
            rank_names = pd.DataFrame(adata_full.uns["rank_disc"]["names"])
            top10 = {c: list(rank_names[c].head(20))
                     for c in adata.obs["leiden_disc"].unique()}
            auto_df = suggest_cluster_names(adata_full, adata.obs["leiden_disc"],
                                            status, cell_labels=cell_lab, top_genes=top10)
            st.session_state["disc_auto"] = auto_df
            for c, row in auto_df[auto_df["auto"]].iterrows():
                sugg[c] = row["label"]
            st.session_state["disc_suggestions"] = sugg.to_dict()
            for c, s in st.session_state["disc_suggestions"].items():
                k = f"manual_label_{c}"
                if k not in st.session_state:
                    st.session_state[k] = s
        st.success(f"Found **{adata.obs['leiden_disc'].nunique()}** clusters — "
                   f"**{int(auto_df['auto'].sum())}** auto-named from their marker "
                   f"genes, {int((~auto_df['auto']).sum())} need a quick review below.")

    if "leiden_disc" in adata.obs.columns and "rank_disc" in adata_full.uns:
        clusters = sorted(adata.obs["leiden_disc"].unique(),
                          key=lambda x: int(x) if x.isdigit() else x)
        counts = adata.obs["leiden_disc"].value_counts()
        rank = adata_full.uns["rank_disc"]
        names_df = pd.DataFrame(rank["names"])
        scores_df = pd.DataFrame(rank["scores"])

        dfc = pd.DataFrame(adata.obsm["X_umap_harmony"][sel], columns=["UMAP1", "UMAP2"])
        dfc["cluster"] = adata.obs["leiden_disc"].to_numpy()[sel]
        st.plotly_chart(px.scatter(dfc, x="UMAP1", y="UMAP2", color="cluster",
                                   opacity=0.6, title="Leiden clusters (Harmony)"),
                        use_container_width=True, key="tab6_disc_umap")

        with st.spinner("Drawing marker dot plot…"):
            var_dict = {c: list(names_df[c].head(disc_topn)) for c in clusters}
            dotfig = sc.pl.dotplot(adata_full, var_names=var_dict, groupby="leiden_disc",
                                   show=False, return_fig=True,
                                   title="Top marker genes per cluster")
            st.pyplot(dotfig)
        with st.expander("Top marker genes per cluster (table)"):
            rows = []
            for c in clusters:
                for i in range(min(disc_topn, len(names_df))):
                    rows.append({"cluster": c, "gene": names_df[c].iloc[i],
                                 "score": round(float(scores_df[c].iloc[i]), 2)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.write("**Name each cluster:**")
        for c in clusters:
            topg = ", ".join(list(names_df[c].head(5)))
            st.text_input(f"Cluster {c} — {counts[c]:,} cells · top genes: {topg}",
                          key=f"manual_label_{c}")
        auto_df = st.session_state.get("disc_auto")
        if auto_df is not None and len(auto_df):
            n_auto = int(auto_df["auto"].sum())
            st.write(f"**Auto-naming:** {n_auto} of {len(auto_df)} clusters were named "
                     "confidently from their marker genes — the rest are pre-filled "
                     "with their best guess for a quick review.")
            show = auto_df.reset_index()[["cluster", "n_cells", "label", "top_score",
                                          "margin", "support", "recall", "rescued", "auto"]]
            for col in ("top_score", "margin", "support", "recall"):
                show[col] = show[col].round(2)
            st.dataframe(show, use_container_width=True, hide_index=True)
            if n_auto and st.button("✨ Apply auto-named clusters", key="disc_apply_auto"):
                mapping = {c: row["label"]
                           for c, row in auto_df[auto_df["auto"]].iterrows()}
                new_manual = adata.obs["leiden_disc"].map(mapping)
                new_manual = pd.Series(new_manual.to_numpy()).fillna("Unassigned").to_numpy()
                if "cell_type_manual" in adata.obs.columns:
                    existing = adata.obs["cell_type_manual"].to_numpy()
                    new_manual = np.where(new_manual == "Unassigned", existing, new_manual)
                adata.obs["cell_type_manual"] = new_manual
                adata_full.obs["cell_type_manual"] = new_manual
                st.success(f"Auto-named **{n_auto}** cluster(s) — switch the selector "
                           "above to “My manual labels” to display them. The rest are "
                           "still in the boxes for review.")
        rcol1, rcol2 = st.columns(2)
        if rcol1.button("↺ Reset to suggestions", key="disc_reset"):
            for c, s in st.session_state.get("disc_suggestions", {}).items():
                st.session_state[f"manual_label_{c}"] = s
        if rcol2.button("✅ Apply my labels", key="disc_apply"):
            mapping = {c: st.session_state[f"manual_label_{c}"] for c in clusters}
            manual = adata.obs["leiden_disc"].map(mapping).to_numpy()
            adata.obs["cell_type_manual"] = manual
            adata_full.obs["cell_type_manual"] = manual
            st.success("Manual labels applied — switch the selector above to "
                       "“My manual labels” to display them.")
    st.subheader("🤖 Gene Bot — ask about any gene")
    st.write(
        "Expression answers are computed directly from your merged dataset — no language model, "
        "nothing hallucinated. Pathway questions are the one exception: they send only the gene "
        "symbol(s) to free public databases (mygene.info, g:Profiler) and are labeled as such."
    )
    st.caption(data_provenance_text(adata_full))
    annotated = "cell_type" in adata_full.obs.columns
    qcol1, qcol2 = st.columns([1, 2])
    bquery = qcol1.text_input("Gene symbol", value="Nrg1", key="bot_gene",
                              help="Case-insensitive — PTPRC matches Ptprc.")
    bquestion = qcol2.selectbox(
        "Question",
        ["Where is this gene expressed?",
         "Is it a known marker gene?",
         "Which cell type does this gene represent?",
         "Compare genes",
         "What marks a cell type?",
         "Does it differ between conditions?",
         "Gene expression in one condition, by cell type",
         "Which pathways involve this gene?",
         "Pathway enrichment for a gene list"],
        key="bot_q",
    )

    if bquestion == "What marks a cell type?":
        all_types = sorted(set(STRUCTURAL_MARKERS) | set(IMMUNE_MARKERS))
        tpick = st.selectbox("Cell type", all_types, index=all_types.index("AT2"),
                             key="bot_ctype")
        panel = "CD45− structural" if tpick in STRUCTURAL_MARKERS else "CD45+ immune"
        markers = STRUCTURAL_MARKERS.get(tpick, IMMUNE_MARKERS.get(tpick, []))
        st.info(f"Paper marker panel for **{tpick}** ({panel}): {', '.join(markers)}")
        if annotated:
            st.write("Specificity in **your** data (needs the Cell Types tab run):")
            st.dataframe(type_specificity(adata_full, tpick, markers),
                         use_container_width=True, hide_index=True)
        else:
            st.warning("Run the cell type annotation (🏷️ Cell Types tab) to see how specific "
                       "these markers are in your data.")
    elif bquestion == "Compare genes":
        st.caption(data_provenance_text(adata_full))
        raw = st.text_input("Genes to compare (comma-separated)", value="Nrg1, Il13",
                            key="bot_genes_cmp",
                            help="2–4 genes work best. Case-insensitive.")
        wanted = [w.strip() for w in raw.replace(";", ",").split(",") if w.strip()]
        genes, missing = [], []
        for w in wanted:
            gg = find_gene(adata_full, w)
            (genes.append(gg) if gg is not None else missing.append(w))
        genes = list(dict.fromkeys(genes))
        if missing:
            st.warning(f"Not found in the data: {', '.join(missing)}")
        if len(genes) >= 2:
            st.write("**Side-by-side summary:**")
            st.dataframe(pd.DataFrame([gene_summary_row(adata_full, gg, annotated)
                                       for gg in genes]),
                         use_container_width=True, hide_index=True)
            st.write("**Co-expression** — Pearson correlation of log-expression "
                     "across all cells:")
            st.dataframe(gene_correlation(adata_full, genes), use_container_width=True)
            st.caption("High positive = the genes tend to appear in the same cells; "
                       "near zero = independent; negative = rarely together.")
            if len(genes) == 2:
                ea = get_logexpr(adata_full, genes[0]) > 0
                eb = get_logexpr(adata_full, genes[1]) > 0
                st.write(f"Cells expressing both: **{int((ea & eb).sum()):,}** "
                         f"({100 * (ea & eb).mean():.1f}%) · "
                         f"only {genes[0]}: {int((ea & ~eb).sum()):,} · "
                         f"only {genes[1]}: {int((~ea & eb).sum()):,}")
            st.write("**Expression by condition, per gene:**")
            cmp_frames = []
            for gg in genes:
                s = gene_group_stats(adata_full, gg,
                                     adata_full.obs["condition"].to_numpy())
                s.insert(0, "gene", gg)
                cmp_frames.append(s)
            st.dataframe(pd.concat(cmp_frames).round(3),
                         use_container_width=True, hide_index=True)
            cols = st.columns(len(genes))
            for col, gg in zip(cols, genes):
                df_g = pd.DataFrame(adata.obsm["X_umap_harmony"][sel],
                                    columns=["UMAP1", "UMAP2"])
                df_g[gg] = get_logexpr(adata_full, gg)[sel]
                col.plotly_chart(px.scatter(df_g, x="UMAP1", y="UMAP2", color=gg,
                                            color_continuous_scale="Viridis",
                                            opacity=0.7, title=f"{gg} — Harmony"),
                                 use_container_width=True, key=f"tab7_cmp_umap_{gg}")
        elif wanted:
            st.info("Enter at least two valid genes to compare.")
    elif bquestion == "Which pathways involve this gene?":
        sym = bquery.strip()
        st.caption("Free mygene.info lookup (Reactome / KEGG / WikiPathways + Gene "
                   "Ontology). Only the gene symbol is sent — no expression data leaves "
                   "this session. Needs internet.")
        if not sym:
            st.warning("Enter a gene symbol.")
        else:
            try:
                pw, go_rows, matched, gname = gene_pathways(sym)
            except Exception as e:
                st.warning(f"Pathway lookup failed (needs internet): {e}")
            else:
                if matched is None:
                    st.info(f"No mouse gene found for '{sym}'.")
                else:
                    in_data = find_gene(adata_full, sym) is not None
                    st.write(f"**{matched}**" + (f" — {gname}" if gname else "") +
                             (" (also in your dataset)" if in_data
                              else " (not detected in your dataset)"))
                    if pw:
                        st.write("**Pathways:**")
                        st.dataframe(pd.DataFrame(pw),
                                     use_container_width=True, hide_index=True)
                    else:
                        st.info("No Reactome / KEGG / WikiPathways entry found for this gene.")
                    if go_rows:
                        st.write("**Gene Ontology — biological process:**")
                        st.dataframe(pd.DataFrame(go_rows),
                                     use_container_width=True, hide_index=True)
    elif bquestion == "Pathway enrichment for a gene list":
        st.caption("Free g:Profiler enrichment (mouse; Reactome + KEGG + GO biological "
                   "process, g:SCS-adjusted p < 0.05) — the IPA-style analysis without a "
                   "license. Only the gene symbols are sent. Needs internet.")
        esrc = st.radio("Gene list source", ["Paste genes", "A cell type's marker panel"],
                        key="bot_enrich_src", horizontal=True)
        if esrc == "Paste genes":
            raw = st.text_area("Genes (comma-separated)",
                               value="Sftpc, Sftpa1, Sftpd, Wfdc2",
                               key="bot_enrich_genes")
            wanted = [w.strip() for w in raw.replace(";", ",").split(",") if w.strip()]
            genes = []
            for w in wanted:
                gg = find_gene(adata_full, w)
                genes.append(gg if gg is not None else w)
            genes = list(dict.fromkeys(genes))
        else:
            all_types = sorted(set(STRUCTURAL_MARKERS) | set(IMMUNE_MARKERS))
            tpick = st.selectbox("Cell type", all_types, index=all_types.index("AT2"),
                                 key="bot_enrich_ctype")
            genes = STRUCTURAL_MARKERS.get(tpick, IMMUNE_MARKERS.get(tpick, []))
            st.info(f"Panel for **{tpick}**: {', '.join(genes)}")
        if st.button("Run pathway enrichment", key="bot_enrich_run"):
            if len(genes) < 2:
                st.warning("Enter at least two genes.")
            else:
                try:
                    rows = pathway_enrichment(genes)
                except Exception as e:
                    st.warning(f"Enrichment API unreachable from this session ({e}). "
                               f"Paste this list into g:Profiler's website instead "
                               f"(https://biit.cs.ut.ee/gprofiler/gost, organism "
                               f"Mus musculus):")
                    st.code(", ".join(genes))
                else:
                    if not rows:
                        st.info("No pathways enriched at g:SCS-adjusted p < 0.05.")
                    else:
                        st.dataframe(pd.DataFrame(rows),
                                     use_container_width=True, hide_index=True)
                        st.caption("'intersection' = your genes in the pathway; "
                                   "'term_size' = pathway size.")
    else:
        g = find_gene(adata_full, bquery)
        if g is None:
            st.warning(f"'{bquery}' not found in the data.")
        else:
            if g != bquery.strip():
                st.caption(f"Matched gene: **{g}**")
            garr_all = get_logexpr(adata_full, g)

            if bquestion == "Where is this gene expressed?":
                m1, m2, m3 = st.columns(3)
                m1.metric("Mean log-expression", f"{garr_all.mean():.3f}")
                m1.metric("Detection rate", f"{100 * (garr_all > 0).mean():.1f}%")
                m3.metric("Cells expressing", f"{int((garr_all > 0).sum()):,}")
                st.write("**By condition:**")
                st.dataframe(gene_group_stats(
                    adata_full, g, adata_full.obs["condition"].to_numpy()
                ).round(3), use_container_width=True, hide_index=True)
                if annotated:
                    ct_stats = gene_group_stats(
                        adata_full, g, adata_full.obs["cell_type"].to_numpy()
                    ).sort_values("mean_expr", ascending=False)
                    st.write("**Top cell types by mean expression (your annotation):**")
                    st.dataframe(ct_stats.head(8).round(3),
                                 use_container_width=True, hide_index=True)
                st.write("**On the Harmony UMAP:**")
                df_h = pd.DataFrame(adata.obsm["X_umap_harmony"][sel],
                                    columns=["UMAP1", "UMAP2"])
                df_h[g] = get_logexpr(adata_full, g)[sel]
                st.plotly_chart(px.scatter(df_h, x="UMAP1", y="UMAP2", color=g,
                                           color_continuous_scale="Viridis", opacity=0.7,
                                           title=f"{g} — Harmony"), use_container_width=True,
                                key="tab7_bot_umap")

            elif bquestion == "Is it a known marker gene?":
                hits = marker_lookup(g)
                if hits:
                    for panel, ct in hits:
                        st.success(f"Yes — canonical marker for **{ct}** "
                                   f"in the paper's {panel} panel.")
                else:
                    st.info(f"**{g}** is not in the paper's marker panels.")
                st.write("**Highest-expressing groups in your data:**")
                grp = ("cell_type" if annotated else "condition")
                top = gene_group_stats(
                    adata_full, g, adata_full.obs[grp].to_numpy()
                ).sort_values("mean_expr", ascending=False).head(8)
                st.dataframe(top.round(3), use_container_width=True, hide_index=True)
                if not annotated:
                    st.caption("Run the Cell Types tab to break this down by cell type.")

            elif bquestion == "Which cell type does this gene represent?":
                hits = marker_lookup(g)
                if hits:
                    for panel, ct in hits:
                        st.success(f"📖 In the paper, **{g}** is a canonical marker of "
                                   f"**{ct}** ({panel} panel).")
                else:
                    st.info(f"📖 **{g}** is not a canonical marker in the paper's panels.")
                if annotated:
                    rep = most_representative_type(adata_full, g)
                    top = rep.iloc[0]
                    st.write(f"**In your data**, {g} is most specific to "
                             f"**{top['group']}** — mean expression {top['mean_expr']:.2f}, "
                             f"**{top['fold_vs_rest']:.1f}×** the rest of the cells, and "
                             f"{100 * top['detection_rate']:.0f}% of those cells express it.")
                    st.dataframe(rep.rename(columns={"group": "cell type"})
                                    .head(8).round(2),
                                 use_container_width=True, hide_index=True)
                else:
                    st.warning("Run the Cell Types tab annotation to see which cell type "
                               "this gene represents in your data.")

            elif bquestion == "Does it differ between conditions?":
                pval = kruskal_by_condition(adata_full, g)
                st.metric("Kruskal-Wallis p-value across conditions", f"{pval:.2e}")
                st.dataframe(gene_group_stats(
                    adata_full, g, adata_full.obs["condition"].to_numpy()
                ).round(3), use_container_width=True, hide_index=True)
                gv = pd.DataFrame({"condition": adata_full.obs["condition"].to_numpy()[sel],
                                   "log1p expression": get_logexpr(adata_full, g)[sel]})
                st.plotly_chart(px.violin(gv, x="condition", y="log1p expression",
                                          color="condition", box=True, points=False,
                                          title=f"{g} expression by condition"),
                                use_container_width=True, key="tab7_bot_violin")

            elif bquestion == "Gene expression in one condition, by cell type":
                st.caption(data_provenance_text(adata_full))
                conds = sorted(adata_full.obs["condition"].astype(str).unique())
                cpick = st.selectbox("Condition", conds, key="bot_cond")
                cmask = adata_full.obs["condition"].to_numpy() == cpick
                sub = adata_full[cmask]
                gsub = get_logexpr(sub, g)
                st.write(f"**{g} in {cpick}** — {int(cmask.sum()):,} cells, "
                         f"mean log-expression {gsub.mean():.3f}, "
                         f"detected in {100 * (gsub > 0).mean():.1f}% of them.")
                if "cell_type" in adata_full.obs.columns:
                    st.write("**By automatic paper-panel label:**")
                    st.dataframe(gene_group_stats(
                        sub, g, sub.obs["cell_type"].to_numpy()
                    ).sort_values("mean_expr", ascending=False).round(3),
                        use_container_width=True, hide_index=True)
                if "cell_type_manual" in adata_full.obs.columns:
                    st.write("**By your manual labels:**")
                    st.dataframe(gene_group_stats(
                        sub, g, sub.obs["cell_type_manual"].to_numpy()
                    ).sort_values("mean_expr", ascending=False).round(3),
                        use_container_width=True, hide_index=True)
                if ("cell_type" not in adata_full.obs.columns
                        and "cell_type_manual" not in adata_full.obs.columns):
                    st.warning("Run the Cell Types tab annotation first to break this "
                               "down by cell type.")
    st.caption("Gene Bot answers are descriptive statistics from the merged matrix — "
               "it does not generate text and cannot browse the literature. Pathway "
               "answers come from the public mygene.info / g:Profiler databases, not "
               "from your data.")
