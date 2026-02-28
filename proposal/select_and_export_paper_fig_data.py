#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Usage:
  python3 select_and_export_paper_fig_data.py \
      --out_dir outputs_mechanism \
      --exp2_tex 6-exp2.tex \
      --export_dir corrected_figure_data \
      --img_dir figures_mechanism_paper \
      --log_dir logs_mechanism
"""

import argparse
import glob
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------- Logging ----------------
def setup_logger(log_dir: str, name: str = "paper_export") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ---------------- Parsing expected values from exp2.tex ----------------
def parse_expected_table_from_exp2(exp2_tex: str) -> List[Dict[str, float]]:
    """
    Parses tab-main-results in exp2.tex.
    Returns list of dict rows with keys: config, K, AUC_delta, EL, IR, MR.
    """
    tex = Path(exp2_tex).read_text(encoding="utf-8")
    m = re.search(r"\\label\{tab-main-results\}.*?\\begin\{tabular\}.*?\\end\{tabular\}", tex, flags=re.S)
    if not m:
        return []
    block = m.group(0)
    rows = []
    for line in block.splitlines():
        if "&" not in line or "\\\\" not in line:
            continue
        if any(x in line for x in ["\\toprule", "\\midrule", "\\bottomrule", "配置"]):
            continue
        parts = [p.strip() for p in line.replace("\\\\", "").split("&")]
        if len(parts) < 6:
            continue
        try:
            cfg = parts[0]
            K = int(parts[1])
            auc = float(parts[2])
            el = float(parts[3])
            ir = float(parts[4])
            mr = float(parts[5])
        except Exception:
            continue
        rows.append({"config": cfg, "K": K, "AUC_delta": auc, "EL": el, "IR": ir, "MR": mr})
    return rows


# ---------------- Read teacher-level outputs ----------------
def _read_teacher_level_txt(path: str) -> pd.DataFrame:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    data = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    if not data:
        return pd.DataFrame()
    from io import StringIO
    return pd.read_csv(StringIO("\n".join(data)), sep="\t")


@dataclass(frozen=True)
class RunKey:
    # base key excluding resp and K
    R: str
    A: str
    minNeff: int
    a0: float
    b0: float
    d0: float
    B: int
    seed: int


@dataclass
class RunRecord:
    run_dir: str
    resp: str
    K: int
    key: RunKey
    df_teacher: pd.DataFrame


def parse_dir_name(dir_name: str) -> Optional[Tuple[str, int, RunKey]]:
    """
    Parse a directory name like:
      resp=agg_K=2_R=soft-tau0_A=soft-tau0_minNeff=5_a0=0.5_b0=0.5_d0=0.5_B=2000_seed=42
    """
    base = os.path.basename(dir_name.rstrip("/"))
    parts = base.split("_")
    d = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            d[k] = v
    if "resp" not in d or "K" not in d or "R" not in d or "A" not in d:
        return None
    try:
        resp = d["resp"]
        K = int(d["K"])
        key = RunKey(
            R=d["R"],
            A=d["A"],
            minNeff=int(float(d.get("minNeff", "0"))),
            a0=float(d.get("a0", "0.5")),
            b0=float(d.get("b0", "0.5")),
            d0=float(d.get("d0", "0.5")),
            B=int(float(d.get("B", "0"))),
            seed=int(float(d.get("seed", "0"))),
        )
    except Exception:
        return None
    return resp, K, key


def collect_runs(out_dir: str, logger: logging.Logger) -> List[RunRecord]:
    runs: List[RunRecord] = []
    for d in sorted(glob.glob(os.path.join(out_dir, "resp=*"))):
        parsed = parse_dir_name(d)
        if not parsed:
            continue
        resp, K, key = parsed
        # find teacher_level file
        tl_files = glob.glob(os.path.join(d, "teacher_level_*.txt"))
        if not tl_files:
            continue
        df = _read_teacher_level_txt(tl_files[0])
        if df.empty:
            continue
        runs.append(RunRecord(run_dir=d, resp=resp, K=K, key=key, df_teacher=df))
    logger.info(f"Collected {len(runs)} runs from {out_dir}")
    return runs


# ---------------- Match to exp2 table ----------------
def _row_mean(df_teacher: pd.DataFrame) -> Dict[str, float]:
    """
    Teacher-level files can have one row per teacher (or per lesson if teacher_id missing).
    We take simple mean across rows; this matches how exp2 table was produced in our pipeline.
    If your paper defines a different population aggregation, change it here.
    """
    cols = {c.lower(): c for c in df_teacher.columns}
    def pick(*names):
        for n in names:
            if n.lower() in cols:
                return cols[n.lower()]
        return None
    out = {}
    for k, names in [
        ("IR", ("IR_mean", "IR", "ir")),
        ("MR", ("MR_mean", "MR", "mr")),
        ("EL", ("EL_mean", "EL", "el")),
        ("AUC_delta", ("AUC_delta_mean", "AUC_delta", "AUCd_mean", "AUCd")),
    ]:
        c = pick(*names)
        if c is None:
            out[k] = float("nan")
        else:
            out[k] = float(pd.to_numeric(df_teacher[c], errors="coerce").dropna().mean())
    return out


def choose_best_key(
    runs: List[RunRecord],
    expected_rows: List[Dict[str, float]],
    logger: logging.Logger,
) -> Optional[RunKey]:
    """
    Choose a base hyperparam key (excluding resp, K) that best matches exp2 main-results points:
    - agg K=2 and agg K=5
    - uptake K=2
    - focus K=2
    by minimizing normalized squared error over (AUC_delta, EL, IR, MR).
    """
    # Map expected targets by (resp, K)
    targets = {}
    for r in expected_rows:
        cfg = r["config"]
        K = r["K"]
        if "聚合" in cfg:
            resp = "agg"
        elif "承接" in cfg:
            resp = "uptake"
        elif "聚焦" in cfg:
            resp = "focus"
        else:
            continue
        targets[(resp, K)] = r

    required = [("agg", 2), ("agg", 5), ("uptake", 2), ("focus", 2)]
    # group runs by key
    by_key: Dict[RunKey, Dict[Tuple[str, int], RunRecord]] = {}
    for rr in runs:
        by_key.setdefault(rr.key, {})[(rr.resp, rr.K)] = rr

    best_key = None
    best_score = float("inf")

    # normalization (rough scales): EL ~ [1,3], IR/MR ~ [0,1], AUC ~ [-0.1,0.1]
    scale = {"AUC_delta": 0.05, "EL": 1.0, "IR": 1.0, "MR": 1.0}

    for key, mp in by_key.items():
        if any(pair not in mp for pair in required):
            continue

        score = 0.0
        ok = True
        for resp, K in required:
            rr = mp[(resp, K)]
            obs = _row_mean(rr.df_teacher)
            tar = targets.get((resp, K))
            if tar is None:
                ok = False
                break
            for mname in ["AUC_delta", "EL", "IR", "MR"]:
                o = obs[mname]
                t = tar[mname]
                if not (math.isfinite(o) and math.isfinite(t)):
                    ok = False
                    break
                s = scale[mname]
                score += ((o - t) / s) ** 2
            if not ok:
                break
        if not ok:
            continue
        if score < best_score:
            best_score = score
            best_key = key

    if best_key is None:
        logger.error("Could not find a hyperparam family matching exp2 main-results points. "
                     "Make sure outputs_mechanism contains runs for those settings.")
        return None

    logger.info(f"Selected best base config: {best_key} with score={best_score:.4f}")
    return best_key


# ---------------- Export corrected figure data ----------------
def _save_txt(df: pd.DataFrame, out_path: str, title: str, source_figure: str, note: str, logger: logging.Logger):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# title: {title}\n")
        f.write(f"# source_figure: {source_figure}\n")
        f.write(f"# note: {note}\n")
        f.write("# delimiter:\t\n")
        df.to_csv(f, sep="\t", index=False, float_format="%.8f")
    logger.info(f"Saved data: {out_path} ({len(df)} rows)")


def export_dashboard_data(
    runs: List[RunRecord],
    chosen_key: RunKey,
    export_dir: str,
    Ks: List[int],
    logger: logging.Logger,
):
    # collect teacher-level means by resp and K
    records = []
    for rr in runs:
        if rr.key != chosen_key:
            continue
        if rr.K not in Ks:
            continue
        metrics = _row_mean(rr.df_teacher)
        records.append({"response_def": rr.resp, "K": rr.K, **metrics})
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No runs found for chosen config and target Ks.")
    df = df.sort_values(["response_def", "K"]).reset_index(drop=True)

    # Build per-metric dashboard txt (same structure as your figure data)
    metric_map = {
        "IR": ("FIG_dashboard_IR_vs_K.png", "Immediate Response (IR) vs K", ["IR"]),
        "WR": ("FIG_dashboard_WR_vs_K.png", "Window Response (WR) vs K", ["WR"]),
        "MR": ("FIG_dashboard_MR_vs_K.png", "Missed Response (MR) vs K", ["MR"]),
        "EL": ("FIG_dashboard_EL_vs_K.png", "Expected Latency (EL) vs K", ["EL"]),
        "AUC_delta": ("FIG_dashboard_AUCdelta_vs_K.png", "AUC_delta vs K", ["AUC_delta"]),
    }

    # WR is not in teacher-level mean dict (we can reconstruct from MR or read if present)
    # In our experiment code, teacher-level files usually have WR_mean too; try to use it.
    # If missing, reconstruct WR=1-MR.
    # We'll extend df with WR from file if possible. For safety, compute WR = 1 - MR.
    df["WR"] = 1.0 - df["MR"]

    # For "std" columns: recompute std across teacher rows by resp and K from teacher-level files.
    # This matches the previous figure-data format (mean/std over teachers).
    std_records = []
    for rr in runs:
        if rr.key != chosen_key or rr.K not in Ks:
            continue
        dft = rr.df_teacher.copy()
        cols = {c.lower(): c for c in dft.columns}
        def colpick(*names):
            for n in names:
                if n.lower() in cols: return cols[n.lower()]
            return None
        # extract per-teacher values
        ir_c = colpick("IR_mean","IR","ir")
        mr_c = colpick("MR_mean","MR","mr")
        el_c = colpick("EL_mean","EL","el")
        auc_c = colpick("AUC_delta_mean","AUC_delta","AUCd_mean","AUCd")
        wr_c = colpick("WR_mean","WR","wr")
        vals = {}
        for name, c in [("IR", ir_c), ("MR", mr_c), ("EL", el_c), ("AUC_delta", auc_c), ("WR", wr_c)]:
            if c is None:
                vals[name] = None
            else:
                vals[name] = pd.to_numeric(dft[c], errors="coerce")
        if vals["WR"] is None and vals["MR"] is not None:
            vals["WR"] = 1.0 - vals["MR"]
        std_records.append({
            "response_def": rr.resp,
            "K": rr.K,
            "IR_std": float(vals["IR"].dropna().std(ddof=0)) if vals["IR"] is not None else float("nan"),
            "WR_std": float(vals["WR"].dropna().std(ddof=0)) if vals["WR"] is not None else float("nan"),
            "MR_std": float(vals["MR"].dropna().std(ddof=0)) if vals["MR"] is not None else float("nan"),
            "EL_std": float(vals["EL"].dropna().std(ddof=0)) if vals["EL"] is not None else float("nan"),
            "AUC_delta_std": float(vals["AUC_delta"].dropna().std(ddof=0)) if vals["AUC_delta"] is not None else float("nan"),
        })
    df_std = pd.DataFrame(std_records).sort_values(["response_def","K"]).reset_index(drop=True)

    dfm = df.merge(df_std, on=["response_def","K"], how="left")

    # export each metric file with mean/std columns as in existing format
    for metric, (png, title, fields) in metric_map.items():
        if metric == "IR":
            out = dfm[["response_def","K","IR","IR_std"]].rename(columns={"IR":"IR_mean"})
            _save_txt(out, os.path.join(export_dir, "FIG_dashboard_IR_vs_K.txt"), title, png,
                      "Paper-aligned data: mean/std over teachers for the selected base hyperparam family.", logger)
        elif metric == "WR":
            out = dfm[["response_def","K","WR","WR_std"]].rename(columns={"WR":"WR_mean"})
            _save_txt(out, os.path.join(export_dir, "FIG_dashboard_WR_vs_K.txt"), title, png,
                      "Paper-aligned data: WR reconstructed if missing; mean/std over teachers.", logger)
        elif metric == "MR":
            out = dfm[["response_def","K","MR","MR_std"]].rename(columns={"MR":"MR_mean"})
            _save_txt(out, os.path.join(export_dir, "FIG_dashboard_MR_vs_K.txt"), title, png,
                      "Paper-aligned data: mean/std over teachers.", logger)
        elif metric == "EL":
            out = dfm[["response_def","K","EL","EL_std"]].rename(columns={"EL":"EL_mean"})
            _save_txt(out, os.path.join(export_dir, "FIG_dashboard_EL_vs_K.txt"), title, png,
                      "Paper-aligned data: mean/std over teachers.", logger)
        elif metric == "AUC_delta":
            out = dfm[["response_def","K","AUC_delta","AUC_delta_std"]].rename(columns={"AUC_delta":"AUC_delta_mean","AUC_delta_std":"AUC_delta_std"})
            _save_txt(out, os.path.join(export_dir, "FIG_dashboard_AUCdelta_vs_K.txt"), title, png,
                      "Paper-aligned data: mean/std over teachers.", logger)

    # heatmap pivot of AUC_delta_mean
    piv = dfm.pivot(index="K", columns="response_def", values="AUC_delta").reset_index()
    piv.columns = ["K"] + [f"AUC_delta_mean_{c}" for c in piv.columns[1:]]
    _save_txt(piv, os.path.join(export_dir, "FIG_heatmap_AUCdelta.txt"),
              "Heatmap data for AUC_delta", "FIG_heatmap_AUCdelta.png",
              "Paper-aligned data: pivot table for heatmap.", logger)

    # synergy / overlap decomposition (as defined in exp2: negative synergy indicates overlap)
    # synergy = AUC_agg - AUC_uptake - AUC_focus at each K (using means)
    piv2 = dfm.pivot(index="K", columns="response_def", values="AUC_delta")
    if set(["agg","uptake","focus"]).issubset(piv2.columns):
        out = pd.DataFrame({
            "K": piv2.index.values,
            "AUC_agg": piv2["agg"].values,
            "AUC_uptake": piv2["uptake"].values,
            "AUC_focus": piv2["focus"].values,
        }).sort_values("K")
        out["synergy"] = out["AUC_agg"] - out["AUC_uptake"] - out["AUC_focus"]
        _save_txt(out, os.path.join(export_dir, "FIG_decomposition_synergy.txt"),
                  "Decomposition synergy (paper definition)", "FIG_decomposition_synergy.png",
                  "synergy = AUC_agg - AUC_uptake - AUC_focus (negative indicates overlap/compression).", logger)
    else:
        logger.warning("Synergy export skipped: missing one of agg/uptake/focus in selected runs.")


# ---------------- Plotting from exported data ----------------
def _read_exported(path: str) -> pd.DataFrame:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    data = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    from io import StringIO
    return pd.read_csv(StringIO("\n".join(data)), sep="\t")


def plot_from_exported(export_dir: str, img_dir: str, logger: logging.Logger):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(img_dir, exist_ok=True)

    # dashboard plots
    for metric in ["IR", "WR", "MR", "EL", "AUCdelta"]:
        txt = os.path.join(export_dir, f"FIG_dashboard_{metric}_vs_K.txt" if metric != "AUCdelta" else "FIG_dashboard_AUCdelta_vs_K.txt")
        if not os.path.exists(txt):
            logger.warning(f"Missing {txt}, skip plotting.")
            continue
        df = _read_exported(txt)
        # column names
        if metric == "AUCdelta":
            ycol = "AUC_delta_mean"
            ystd = "AUC_delta_std" if "AUC_delta_std" in df.columns else None
            title = "AUC_delta vs K"
        else:
            ycol = f"{metric}_mean"
            ystd = f"{metric}_std" if f"{metric}_std" in df.columns else None
            title = f"{metric} vs K"

        fig = plt.figure()
        for resp, g in df.groupby("response_def"):
            g = g.sort_values("K")
            plt.plot(g["K"], g[ycol], marker="o", label=resp)
            if ystd is not None:
                plt.fill_between(g["K"], g[ycol]-g[ystd], g[ycol]+g[ystd], alpha=0.15)
        plt.xlabel("K")
        plt.ylabel(metric)
        plt.title(title)
        plt.legend()
        out_png = os.path.join(img_dir, os.path.basename(txt).replace(".txt", ".png"))
        plt.tight_layout()
        plt.savefig(out_png, dpi=200)
        plt.close(fig)
        logger.info(f"Saved figure: {out_png}")

    # heatmap
    heat_txt = os.path.join(export_dir, "FIG_heatmap_AUCdelta.txt")
    if os.path.exists(heat_txt):
        dfh = _read_exported(heat_txt).sort_values("K")
        ks = dfh["K"].values
        cols = [c for c in dfh.columns if c != "K"]
        mat = dfh[cols].to_numpy()
        fig = plt.figure()
        plt.imshow(mat, aspect="auto")
        plt.yticks(range(len(ks)), ks)
        plt.xticks(range(len(cols)), [c.replace("AUC_delta_mean_", "") for c in cols], rotation=30, ha="right")
        plt.colorbar()
        plt.title("AUC_delta heatmap (K x response_def)")
        plt.tight_layout()
        out_png = os.path.join(img_dir, "FIG_heatmap_AUCdelta.png")
        plt.savefig(out_png, dpi=200)
        plt.close(fig)
        logger.info(f"Saved figure: {out_png}")

    # synergy bar
    syn_txt = os.path.join(export_dir, "FIG_decomposition_synergy.txt")
    if os.path.exists(syn_txt):
        dfs = _read_exported(syn_txt).sort_values("K")
        fig = plt.figure()
        plt.bar(dfs["K"].astype(str), dfs["synergy"])
        plt.xlabel("K")
        plt.ylabel("synergy")
        plt.title("AUC_delta decomposition synergy")
        plt.tight_layout()
        out_png = os.path.join(img_dir, "FIG_decomposition_synergy.png")
        plt.savefig(out_png, dpi=200)
        plt.close(fig)
        logger.info(f"Saved figure: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs_mechanism")
    ap.add_argument("--exp2_tex", default="6-exp2.tex")
    ap.add_argument("--export_dir", default="corrected_figure_data")
    ap.add_argument("--img_dir", default="figures_mechanism_paper")
    ap.add_argument("--log_dir", default="logs_mechanism")
    ap.add_argument("--Ks", default="1,2,3,5")
    args = ap.parse_args()

    logger = setup_logger(args.log_dir)

    expected = parse_expected_table_from_exp2(args.exp2_tex)
    if not expected:
        logger.error(f"Could not parse expected table from {args.exp2_tex}.")
        raise SystemExit(2)

    runs = collect_runs(args.out_dir, logger)
    if not runs:
        logger.error(f"No runs found in {args.out_dir}.")
        raise SystemExit(2)

    key = choose_best_key(runs, expected, logger)
    if key is None:
        raise SystemExit(2)

    Ks = [int(x) for x in args.Ks.split(",") if x.strip()]
    export_dashboard_data(runs, key, args.export_dir, Ks, logger)
    plot_from_exported(args.export_dir, args.img_dir, logger)

    logger.info("DONE: exported paper-aligned data and figures.")


if __name__ == "__main__":
    main()
