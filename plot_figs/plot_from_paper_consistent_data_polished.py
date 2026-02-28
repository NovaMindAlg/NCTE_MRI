#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Polished plotting for "paper_consistent_figure_data" exports.

Changes vs previous polished version:
  - Legends/labels in English only (avoid CJK glyph/font warnings)
  - No variance printing; no large uncertainty bands
  - Robust metric-column mapping (AUC_delta_mean vs AUCdelta_mean, etc.)
  - Same "high-end" visual style: thick rounded lines, halo markers, subtle grid

Input: directory containing the exported .txt (TSV with # comments) files:
  FIG_dashboard_IR_vs_K.txt
  FIG_dashboard_WR_vs_K.txt
  FIG_dashboard_MR_vs_K.txt
  FIG_dashboard_EL_vs_K.txt
  FIG_dashboard_AUCdelta_vs_K.txt
  FIG_heatmap_AUCdelta.txt
  FIG_decomposition_synergy.txt

Output: corresponding PNGs into --img_dir

Usage:
  python3 plot_from_paper_consistent_data_polished_v2.py \
    --data_dir paper_consistent_figure_data --img_dir figures --log_dir logs
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------- Logging ----------------
def setup_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("paper_figs_polished")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(os.path.join(log_dir, "plot_from_paper_consistent_data_polished_v2.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------- IO ----------------
def read_tsv_with_comments(path: str) -> pd.DataFrame:
    """Read TSV where header may be preceded by '#' comment lines."""
    lines: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            if ln.lstrip().startswith("#"):
                continue
            lines.append(ln.rstrip("\n"))
    if not lines:
        raise ValueError(f"Empty data file (after removing comments): {path}")
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines)), sep="\t")
    return df


# ---------------- Style ----------------
RESP_LABEL = {
    "agg": "Aggregated",
    "uptake": "Uptake",
    "focus": "Focusing ",
}

RESP_ORDER = ["agg", "uptake", "focus"]

PALETTE = {
    "agg": "#0E5A74",    # deep teal
    "uptake": "#3D7EA6", # lighter teal-blue
    "focus": "#FF7F0E",  # orange highlight
}

def set_rcparams():
    # Keep default fonts but ensure no CJK is required (labels are English)
    plt.rcParams.update({
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
    })


# ---------------- Helpers ----------------
def smooth_curve(x: np.ndarray, y: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Prefer cubic spline if scipy present; else linear interp + light smoothing."""
    try:
        from scipy.interpolate import make_interp_spline  # type: ignore
        k = 3 if len(x) >= 4 else 1
        spl = make_interp_spline(x, y, k=k)
        return spl(xs)
    except Exception:
        yy = np.interp(xs, x, y)
        win = 9 if len(yy) >= 9 else max(3, len(yy) // 2 * 2 + 1)
        ker = np.ones(win, dtype=float) / float(win)
        ypad = np.pad(yy, (win // 2, win // 2), mode="edge")
        return np.convolve(ypad, ker, mode="valid")


def find_mean_col(df: pd.DataFrame, metric: str) -> str:
    """
    Map metric name to the actual mean column in exported files.
    For most metrics: {metric}_mean
    For AUCdelta: AUC_delta_mean is the standard name in exports.
    """
    candidates = []
    if metric.lower() in ["aucdelta", "auc_delta", "aucΔ".lower()]:
        candidates = ["AUC_delta_mean", "AUCdelta_mean", "AUCΔ_mean"]
    else:
        candidates = [f"{metric}_mean", f"{metric.lower()}_mean", f"{metric.upper()}_mean"]
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Cannot find mean column for metric='{metric}'. Tried {candidates}. Available columns: {list(df.columns)}")


def order_resp_values(vals: List[str]) -> List[str]:
    vals = list(dict.fromkeys(vals))  # unique preserving
    vals_sorted = [v for v in RESP_ORDER if v in vals]
    vals_sorted += [v for v in vals if v not in vals_sorted]
    return vals_sorted


def nice_axes(ax: plt.Axes):
    ax.set_facecolor("white")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_alpha(0.25)
    ax.spines["bottom"].set_alpha(0.25)
    ax.tick_params(axis="both", which="both", length=0, labelcolor="#555555")
    ax.grid(True, axis="y", alpha=0.12, linewidth=1.0)
    ax.grid(False, axis="x")


def halo_markers(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str):
    halo = "#E9EEF2"
    ax.scatter(x, y, s=180, color=halo, edgecolor="none", zorder=4)
    ax.scatter(x, y, s=115, color=color, edgecolor="white", linewidth=2.6, zorder=5)


# ---------------- Plots ----------------
def plot_metric_vs_k(
    df: pd.DataFrame,
    metric: str,
    out_png: str,
    logger: logging.Logger,
    smooth: bool = True,
):
    """
    Line plot of metric_mean vs K for each response_def.
    No variance band; just thick smooth curve + halo markers at observed points.
    """
    df = df.copy()
    df["K"] = pd.to_numeric(df["K"], errors="coerce")
    df = df.dropna(subset=["K"])
    mean_col = find_mean_col(df, metric)

    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    fig.patch.set_facecolor("white")
    nice_axes(ax)

    resp_vals = order_resp_values(sorted(df["response_def"].astype(str).unique().tolist()))
    for resp in resp_vals:
        sub = df[df["response_def"].astype(str) == resp].dropna(subset=[mean_col])
        if sub.empty:
            continue
        sub = sub.sort_values("K")
        x = sub["K"].to_numpy(dtype=float)
        y = sub[mean_col].to_numpy(dtype=float)

        color = PALETTE.get(resp, "#0E5A74")

        # smooth curve
        if smooth and len(x) >= 2:
            xs = np.linspace(float(np.min(x)), float(np.max(x)), max(250, int(80 * (len(x) - 1))))
            ys = smooth_curve(x, y, xs)
            ax.plot(xs, ys, color=color, linewidth=4.8,
                    solid_capstyle="round", solid_joinstyle="round", zorder=3,
                    label=RESP_LABEL.get(resp, resp))
        else:
            ax.plot(x, y, color=color, linewidth=4.8,
                    solid_capstyle="round", solid_joinstyle="round", zorder=3,
                    label=RESP_LABEL.get(resp, resp))

        # halo markers at true points
        halo_markers(ax, x, y, color)

    # baseline for AUCdelta
    if metric.lower() in ["aucdelta", "auc_delta"]:
        ax.axhline(0.0, linewidth=1.2, linestyle="--", alpha=0.55, color="#2f2f2f", zorder=2)

    ax.set_xlabel("Window length K (exchange steps)", color="#333333")
    ylabel_map = {
        "IR": "Immediate Responsiveness (IR)",
        "WR": "Window Responsiveness (WR)",
        "MR": "Miss Rate (MR)",
        "EL": "Expected Lag (EL)",
        "AUCdelta": r"Area Under $\Delta$ Curve ($AUC_\Delta$)",
    }
    ax.set_ylabel(ylabel_map.get(metric, metric), color="#333333")

    # ax.legend(frameon=False, loc="upper left")
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_png}")


def plot_heatmap_auc_delta(
    df: pd.DataFrame,
    out_png: str,
    logger: logging.Logger,
):
    """
    Heatmap: K x response_def for AUC_delta_mean columns.
    """
    df = df.copy()
    # Some exported heatmaps are already wide format (K + columns per resp).
    # If the file is in long format, pivot it.
    if "response_def" in df.columns and "K" in df.columns:
        mean_col = find_mean_col(df, "AUCdelta")
        df["K"] = pd.to_numeric(df["K"], errors="coerce")
        df = df.dropna(subset=["K", "response_def", mean_col])
        piv = df.pivot_table(index="K", columns="response_def", values=mean_col, aggfunc="mean")
    else:
        # wide format: first col K, others like AUC_delta_mean_agg
        kcol = "K" if "K" in df.columns else df.columns[0]
        df[kcol] = pd.to_numeric(df[kcol], errors="coerce")
        df = df.dropna(subset=[kcol])
        df = df.sort_values(kcol)
        # Extract resp columns
        piv = df.set_index(kcol)
        # Normalize column names to resp keys
        rename = {}
        for c in piv.columns:
            lc = str(c).lower()
            if "agg" in lc:
                rename[c] = "agg"
            elif "uptake" in lc:
                rename[c] = "uptake"
            elif "focus" in lc:
                rename[c] = "focus"
        piv = piv.rename(columns=rename)
        piv = piv[[c for c in RESP_ORDER if c in piv.columns]]

    piv = piv.sort_index()
    cols = order_resp_values(list(piv.columns))
    piv = piv[cols]

    # data
    Z = piv.to_numpy(dtype=float)
    Ks = piv.index.to_numpy(dtype=float)

    v = float(np.nanmax(np.abs(Z))) if np.isfinite(Z).any() else 1.0
    v = max(v, 1e-6)

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([RESP_LABEL.get(c, c) for c in cols], rotation=0, ha="right")
    ax.set_yticks(np.arange(len(Ks)))
    ax.set_yticklabels([f"K={int(k)}" for k in Ks])

    # annotate values
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            val = Z[i, j]
            if not np.isfinite(val):
                continue
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=10, color="#222222")

    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0, labelcolor="#444444")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_alpha(0.25)
    cbar.ax.tick_params(length=0, labelsize=10)
    cbar.set_label(r"$AUC_\Delta$", fontsize=11, color="#333333")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_png}")


def plot_decomposition_synergy(
    df: pd.DataFrame,
    out_png: str,
    logger: logging.Logger,
):
    """
    Decomposition plot:
      - grouped bars for AUC_agg, AUC_uptake, AUC_focus
      - synergy overlay line with halo markers
    """
    df = df.copy()
    df["K"] = pd.to_numeric(df["K"], errors="coerce")
    df = df.dropna(subset=["K"])
    df = df.sort_values("K")

    need = ["AUC_agg", "AUC_uptake", "AUC_focus", "synergy"]
    for c in need:
        if c not in df.columns:
            raise KeyError(f"Missing required column '{c}' in synergy file. Available: {list(df.columns)}")

    x = df["K"].to_numpy(dtype=float)
    auc_agg = df["AUC_agg"].to_numpy(dtype=float)
    auc_upt = df["AUC_uptake"].to_numpy(dtype=float)
    auc_foc = df["AUC_focus"].to_numpy(dtype=float)
    syn = df["synergy"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    fig.patch.set_facecolor("white")
    nice_axes(ax)

    width = 0.22
    ax.bar(x - width, auc_agg, width=width, alpha=0.85, color=PALETTE["agg"], label=r"$AUC_\Delta (Agg)$")
    ax.bar(x,         auc_upt, width=width, alpha=0.75, color=PALETTE["uptake"], label=r"$AUC_\Delta (Uptake)$")
    ax.bar(x + width, auc_foc, width=width, alpha=0.75, color=PALETTE["focus"], label=r"$AUC_\Delta (Focusing)$")

    ax.axhline(0.0, linewidth=1.2, linestyle="--", alpha=0.55, color="#2f2f2f", zorder=2)

    ax2 = ax.twinx()
    ax2.set_facecolor("none")
    for s in ["top", "left"]:
        ax2.spines[s].set_visible(False)
    ax2.spines["right"].set_alpha(0.22)
    ax2.tick_params(axis="y", which="both", length=0, labelcolor="#555555")

    # synergy line
    xs = np.linspace(float(np.min(x)), float(np.max(x)), max(250, int(80 * (len(x) - 1)))) if len(x) > 1 else x
    if len(x) > 1:
        syn_s = smooth_curve(x, syn, xs)
        ax2.plot(xs, syn_s, color="#111111", linewidth=3.6, solid_capstyle="round",
                 zorder=4, label="Synergy (Agg - Uptake - Focus)")
    else:
        ax2.plot(x, syn, color="#111111", linewidth=3.6, solid_capstyle="round",
                 zorder=4, label="Synergy (Agg - Uptake - Focus)")
    halo_markers(ax2, x, syn, "#111111")

    ax.set_xlabel("Window length K (exchange steps)", color="#333333")
    ax.set_ylabel(r"$AUC_\Delta$ components", color="#333333")
    ax2.set_ylabel("Synergy", color="#333333")

    # highlight most negative synergy point (if any)
    if np.isfinite(syn).any():
        j = int(np.nanargmin(syn))
        ax2.scatter([x[j]], [syn[j]], s=240, color="#E9EEF2", edgecolor="none", zorder=6)
        ax2.scatter([x[j]], [syn[j]], s=160, color="#D62728", edgecolor="white", linewidth=2.6, zorder=7)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", ncol=1)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_png}")


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Directory with exported figure-data txt files")
    ap.add_argument("--img_dir", required=True, help="Directory to save PNGs")
    ap.add_argument("--log_dir", default="logs", help="Directory to save logs")
    ap.add_argument("--no_smooth", action="store_true", help="Disable curve smoothing")
    args = ap.parse_args()

    set_rcparams()
    logger = setup_logger(args.log_dir)
    os.makedirs(args.img_dir, exist_ok=True)

    # Dashboard curves
    dash_files = [
        ("IR", "FIG_dashboard_IR_vs_K.txt", "FIG_dashboard_IR_vs_K.png"),
        ("WR", "FIG_dashboard_WR_vs_K.txt", "FIG_dashboard_WR_vs_K.png"),
        ("MR", "FIG_dashboard_MR_vs_K.txt", "FIG_dashboard_MR_vs_K.png"),
        ("EL", "FIG_dashboard_EL_vs_K.txt", "FIG_dashboard_EL_vs_K.png"),
        ("AUCdelta", "FIG_dashboard_AUCdelta_vs_K.txt", "FIG_dashboard_AUCdelta_vs_K.png"),
    ]
    for metric, in_txt, out_png in dash_files:
        p = os.path.join(args.data_dir, in_txt)
        if not os.path.exists(p):
            logger.warning(f"Missing file: {p} (skip)")
            continue
        df = read_tsv_with_comments(p)
        plot_metric_vs_k(
            df=df,
            metric=metric,
            out_png=os.path.join(args.img_dir, out_png),
            logger=logger,
            smooth=(not args.no_smooth),
        )

    # Heatmap
    heat_txt = os.path.join(args.data_dir, "FIG_heatmap_AUCdelta.txt")
    if os.path.exists(heat_txt):
        dfh = read_tsv_with_comments(heat_txt)
        plot_heatmap_auc_delta(dfh, os.path.join(args.img_dir, "FIG_heatmap_AUCdelta.png"), logger)
    else:
        logger.warning(f"Missing file: {heat_txt} (skip)")

    # Synergy
    syn_txt = os.path.join(args.data_dir, "FIG_decomposition_synergy.txt")
    if os.path.exists(syn_txt):
        dfs = read_tsv_with_comments(syn_txt)
        plot_decomposition_synergy(dfs, os.path.join(args.img_dir, "FIG_decomposition_synergy.png"), logger)
    else:
        logger.warning(f"Missing file: {syn_txt} (skip)")

    logger.info(f"Done. Figures saved to: {args.img_dir}")


if __name__ == "__main__":
    main()
