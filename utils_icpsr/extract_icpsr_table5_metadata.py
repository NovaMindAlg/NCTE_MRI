#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract Table-5-required outcomes + covariates from ICPSR 36095.

Enhancement:
  - Optional DS0 crosswalk to fill missing keys (NCTETID/OBSYEAR) using OBSID.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _read_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".dta":
        return pd.read_stata(path)
    if ext in (".sav", ".zsav"):
        return pd.read_spss(path)
    raise ValueError(f"Unsupported file extension: {ext}")


def _lower_map_cols(df: pd.DataFrame) -> Dict[str, str]:
    return {c.lower(): c for c in df.columns}


def _get_col(df: pd.DataFrame, name: str) -> str:
    m = _lower_map_cols(df)
    if name in df.columns:
        return name
    if name.lower() in m:
        return m[name.lower()]
    raise KeyError(f"Column '{name}' not found. Available: {list(df.columns)[:50]} ...")


def _safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _standardize(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            mu = out[c].mean(skipna=True)
            sd = out[c].std(skipna=True, ddof=0)
            if sd and not np.isnan(sd) and sd > 0:
                out[c] = (out[c] - mu) / sd
    return out


def _guess_ds0_cols(ds0: pd.DataFrame) -> Tuple[str, str, str]:
    """
    Try to find OBSID, NCTETID, OBSYEAR in DS0 (case-insensitive).
    If not found, raise with column list so user can decide.
    """
    cols = _lower_map_cols(ds0)
    candidates = {
        "obsid": ["obsid", "obs_id", "observationid", "observation_id"],
        "nctetid": ["nctetid", "teacherid", "teacher_id", "tchid", "tid"],
        "obsyear": ["obsyear", "obs_year", "year", "schoolyear", "school_year"],
    }

    def pick(key: str) -> Optional[str]:
        for cand in candidates[key]:
            if cand in cols:
                return cols[cand]
        return None

    obsid = pick("obsid")
    tid = pick("nctetid")
    year = pick("obsyear")

    if not (obsid and tid and year):
        raise ValueError(
            "Cannot auto-detect DS0 key columns (need OBSID, NCTETID, OBSYEAR). "
            f"Available columns: {list(ds0.columns)[:80]} ..."
        )
    return obsid, tid, year


def _attach_keys_from_ds0(df: pd.DataFrame, ds0: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    If df has OBSID but missing NCTETID or OBSYEAR, try to fill from DS0 crosswalk.
    """
    if ds0 is None:
        return df

    # detect key columns in df
    cols = _lower_map_cols(df)
    has_obsid = "obsid" in cols
    if not has_obsid:
        return df  # can't help

    obsid_col_df = cols["obsid"]

    # if already has both, skip
    has_tid = "nctetid" in cols
    has_year = "obsyear" in cols
    if has_tid and has_year:
        return df

    obsid0, tid0, year0 = _guess_ds0_cols(ds0)
    xw = ds0[[obsid0, tid0, year0]].drop_duplicates().copy()
    xw = xw.rename(columns={obsid0: obsid_col_df, tid0: "NCTETID__ds0", year0: "OBSYEAR__ds0"})

    out = df.merge(xw, on=obsid_col_df, how="left")

    # fill if missing
    if not has_tid:
        out["NCTETID"] = out["NCTETID__ds0"]
    else:
        # normalize to canonical column name
        out = out.rename(columns={cols["nctetid"]: "NCTETID"})
    if not has_year:
        out["OBSYEAR"] = out["OBSYEAR__ds0"]
    else:
        out = out.rename(columns={cols["obsyear"]: "OBSYEAR"})

    out = out.drop(columns=[c for c in ["NCTETID__ds0", "OBSYEAR__ds0"] if c in out.columns])
    out = out.rename(columns={obsid_col_df: "OBSID"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)

    ap.add_argument("--mqi_file", required=True)
    ap.add_argument("--class_file", required=True)
    ap.add_argument("--teacher_file", required=True)
    ap.add_argument("--classroom_file", required=True)
    ap.add_argument("--va_file", required=True)

    ap.add_argument("--ds0_file", default="", help="Optional DS0 Study-Level Files (crosswalk).")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Optional DS0
    ds0 = None
    if args.ds0_file:
        ds0 = _read_any(args.ds0_file)

    # ---------- MQI ----------
    mqi = _read_any(args.mqi_file)
    mqi = _attach_keys_from_ds0(mqi, ds0)  # ensures OBSID/NCTETID/OBSYEAR present if possible

    mqi_col = _get_col(mqi, cfg["outcomes"]["mqi_lesson_quality"])
    mqi_df = mqi[["OBSID", "NCTETID", "OBSYEAR", mqi_col]].copy()
    mqi_df = mqi_df.rename(columns={mqi_col: "mqi5"})
    mqi_df["mqi5"] = _safe_numeric(mqi_df["mqi5"])
    mqi_df = mqi_df.groupby(["OBSID", "NCTETID", "OBSYEAR"], as_index=False)["mqi5"].mean()

    # ---------- CLASS ----------
    cls = _read_any(args.class_file)
    cls = _attach_keys_from_ds0(cls, ds0)  # make sure at least OBSID exists (and ideally NCTETID/OBSYEAR)

    class_vars = {
        "clinsdt": cfg["outcomes"]["class_instructional_dialogue"],
        "clts": cfg["outcomes"]["class_teacher_sensitivity"],
        "clrsp": cfg["outcomes"]["class_regard_student_perspectives"],
        "clpc": cfg["outcomes"]["class_positive_climate"],
    }
    keep_cols = ["OBSID"]
    rename_map = {}
    for out_name, col in class_vars.items():
        src = _get_col(cls, col)
        keep_cols.append(src)
        rename_map[src] = out_name

    cls_df = cls[keep_cols].copy().rename(columns=rename_map)
    for k in class_vars.keys():
        cls_df[k] = _safe_numeric(cls_df[k])
    # average to lesson (transcript)
    cls_df = cls_df.groupby("OBSID", as_index=False)[list(class_vars.keys())].mean()

    # ---------- Teacher covariates ----------
    tch = _read_any(args.teacher_file)
    # teacher file should have NCTETID; if it has OBSID only, DS0 can help, but generally it's teacher-keyed
    cols_t = _lower_map_cols(tch)
    if "nctetid" not in cols_t and ds0 is not None and "obsid" in cols_t:
        # try attach keys, then dedupe to teacher-level
        tch = _attach_keys_from_ds0(tch, ds0)

    tid_t = _get_col(tch, cfg["id_cols"]["teacher_id"]) if cfg["id_cols"]["teacher_id"] in tch.columns or cfg["id_cols"]["teacher_id"].lower() in _lower_map_cols(tch) else _get_col(tch, "NCTETID")
    teach_map = {"NCTETID": tid_t}
    for out_name, col_name in cfg["teacher_covariates"].items():
        teach_map[out_name] = _get_col(tch, col_name)
    tch_df = tch[list(teach_map.values())].copy()
    tch_df = tch_df.rename(columns={v: k for k, v in teach_map.items()})
    for c in cfg["teacher_covariates"].keys():
        tch_df[c] = _safe_numeric(tch_df[c])
    tch_df = tch_df.drop_duplicates(subset=["NCTETID"])

    # ---------- Classroom composition covariates ----------
    crm = _read_any(args.classroom_file)
    crm = _attach_keys_from_ds0(crm, ds0)

    class_map = {"OBSID": "OBSID"}
    keep_cols = ["OBSID"]
    rename_map = {}
    for out_name, col_name in cfg["classroom_covariates"].items():
        src = _get_col(crm, col_name)
        keep_cols.append(src)
        rename_map[src] = out_name
    crm_df = crm[keep_cols].copy().rename(columns=rename_map)
    for c in cfg["classroom_covariates"].keys():
        crm_df[c] = _safe_numeric(crm_df[c])
    crm_df = crm_df.groupby("OBSID", as_index=False)[list(cfg["classroom_covariates"].keys())].mean()

    # ---------- Merge transcript-level outcomes + covariates ----------
    transcript = mqi_df.merge(cls_df, on="OBSID", how="left")
    transcript = transcript.merge(crm_df, on="OBSID", how="left")
    transcript = transcript.merge(tch_df, on="NCTETID", how="left")

    transcript = _standardize(transcript, ["mqi5", "clinsdt", "clts", "clrsp", "clpc"])

    os.makedirs(args.out_dir, exist_ok=True)
    out_trans = os.path.join(args.out_dir, "transcript_outcomes_covars.csv")
    transcript.to_csv(out_trans, index=False)
    print(f"Wrote transcript outcomes+covariates: {out_trans} ({len(transcript):,} rows)")

    # ---------- Value-added (teacher-year) ----------
    va = _read_any(args.va_file)

    # try normalize columns
    cols_v = _lower_map_cols(va)
    if "nctetid" not in cols_v and ds0 is not None and "obsid" in cols_v:
        va = _attach_keys_from_ds0(va, ds0)

    tid_v = _get_col(va, cfg["id_cols"]["teacher_id"]) if cfg["id_cols"]["teacher_id"] in va.columns or cfg["id_cols"]["teacher_id"].lower() in _lower_map_cols(va) else _get_col(va, "NCTETID")
    year_v = _get_col(va, cfg["id_cols"]["obs_year"]) if cfg["id_cols"]["obs_year"] in va.columns or cfg["id_cols"]["obs_year"].lower() in _lower_map_cols(va) else _get_col(va, "OBSYEAR")
    va_col = _get_col(va, cfg["outcomes"]["value_added_math"])

    va_df = va[[tid_v, year_v, va_col]].copy()
    va_df = va_df.rename(columns={tid_v: "NCTETID", year_v: "OBSYEAR", va_col: "value_added"})
    va_df["value_added"] = _safe_numeric(va_df["value_added"])
    va_df = _standardize(va_df, ["value_added"])

    ty = va_df.merge(tch_df, on="NCTETID", how="left")
    out_va = os.path.join(args.out_dir, "teacher_year_va_covars.csv")
    ty.to_csv(out_va, index=False)
    print(f"Wrote teacher-year VA+covariates: {out_va} ({len(ty):,} rows)")


if __name__ == "__main__":
    main()
