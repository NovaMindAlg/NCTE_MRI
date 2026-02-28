#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate discourse features at transcript level for Table 5.

Inputs:
  - single_utterances.csv
  - paired_utterances.csv
  - student_utterances.csv
  - predictions from 5 classifiers (tsv with index_col + pred)
  - ICPSR MQI file for counting 7.5-min segments via SEGMENT==1 rows

Outputs:
  - transcript_features.csv (one row per OBSID transcript)
  - teacher_year_features.csv (mean-aggregated to teacher-year; used for value-added regressions)

Feature definitions (approx. paper):
  - Student/Teacher on task: count of exchanges flagged on-task (pred==1), normalized per segment
  - Teacher uptake, focusing question: count of exchanges flagged (pred==1), normalized per segment
  - Student reasoning: count of student utterances flagged (pred==1), normalized per segment
  - Student turn %: fraction of turns by students
  - Student word %: fraction of words spoken by students

Notes:
  - transcript_issues (optional) can exclude low-quality transcripts by OBSID.
"""

from __future__ import annotations

import argparse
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


def _load_preds(pred_tsv: str, index_col: str) -> pd.DataFrame:
    df = pd.read_csv(pred_tsv, sep="\t")
    if index_col not in df.columns:
        raise ValueError(f"Pred file {pred_tsv} missing index col '{index_col}'. Columns: {list(df.columns)}")
    if "pred" not in df.columns:
        raise ValueError(f"Pred file {pred_tsv} missing 'pred'. Columns: {list(df.columns)}")
    df = df[[index_col, "pred"]].copy()
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    return df


def _load_transcript_issues(path: str) -> set:
    bad = set()
    if not path:
        return bad
    if not os.path.exists(path):
        return bad
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                bad.add(t)
    return bad


def _segments_per_obsid(mqi_file: str) -> pd.DataFrame:
    """Return df[OBSID, NCTETID, OBSYEAR, n_segments].

    Uses DS0002 MQI file which contains SEGMENT (0 lesson, 1 segment) and OBSYEAR.
    We count rows where SEGMENT==1 for each OBSID as class duration in 7.5-min segments.
    """
    mqi = _read_any(mqi_file)
    cols = {c.lower(): c for c in mqi.columns}
    required = ["obsid", "nctetid", "segment", "obsyear"]
    for r in required:
        if r not in cols:
            raise ValueError(
                f"MQI file missing required column {r.upper()} (case-insensitive). Available: {list(mqi.columns)[:30]}..."
            )
    obsid = cols["obsid"]
    tid = cols["nctetid"]
    segment = cols["segment"]
    obsyear = cols["obsyear"]

    seg = mqi[[obsid, tid, obsyear, segment]].copy()
    seg["is_seg"] = (seg[segment] == 1).astype(int)
    out = (
        seg.groupby(obsid, as_index=False)
        .agg(
            NCTETID=(tid, "first"),
            OBSYEAR=(obsyear, "first"),
            n_segments=("is_seg", "sum"),
        )
        .rename(columns={obsid: "OBSID"})
    )
    out["n_segments"] = out["n_segments"].replace(0, np.nan)
    return out


def _word_count(s: str) -> int:
    if not isinstance(s, str):
        s = str(s)
    s = s.strip()
    if not s:
        return 0
    return len(s.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single_utterances", required=True)
    ap.add_argument("--paired_utterances", required=True)
    ap.add_argument("--student_utterances", required=True)
    ap.add_argument("--mqi_file", required=True)

    ap.add_argument("--pred_student_on_task", required=True)
    ap.add_argument("--pred_teacher_on_task", required=True)
    ap.add_argument("--pred_high_uptake", required=True)
    ap.add_argument("--pred_focusing_question", required=True)
    ap.add_argument("--pred_student_reasoning", required=True)

    ap.add_argument("--transcript_issues", default="")
    ap.add_argument("--out_transcript_csv", required=True)
    ap.add_argument("--out_teacher_year_csv", required=True)
    args = ap.parse_args()

    bad_obsids = _load_transcript_issues(args.transcript_issues)

    # Load base tables
    single = pd.read_csv(args.single_utterances)
    paired = pd.read_csv(args.paired_utterances)
    student_utt = pd.read_csv(args.student_utterances)

    # Required cols
    for col in ["OBSID"]:
        if col not in single.columns or col not in paired.columns:
            raise ValueError("Expected OBSID in both single_utterances and paired_utterances.")

    # Remove bad transcripts if provided
    if bad_obsids:
        single = single[~single["OBSID"].astype(str).isin(bad_obsids)].copy()
        paired = paired[~paired["OBSID"].astype(str).isin(bad_obsids)].copy()
        student_utt = student_utt[~student_utt["OBSID"].astype(str).isin(bad_obsids)].copy()

    # Segments per transcript from MQI
    seg = _segments_per_obsid(args.mqi_file)

    if bad_obsids:
        seg = seg[~seg["OBSID"].astype(str).isin(bad_obsids)].copy()

    # ---------- Student/Teacher turn & word percentages ----------
    # Infer speaker column
    speaker_col = None
    for cand in ["speaker", "Speaker", "SPEAKER", "spkr"]:
        if cand in single.columns:
            speaker_col = cand
            break
    if speaker_col is None:
        raise ValueError(f"single_utterances is missing a speaker column. Available: {list(single.columns)[:30]}")

    text_col = "text" if "text" in single.columns else None
    if text_col is None:
        raise ValueError(f"single_utterances is missing a text column. Available: {list(single.columns)[:30]}")

    single["_spk"] = single[speaker_col].astype(str).str.strip().str.lower()
    # treat anything starting with 's' as student, 't' as teacher as a fallback
    is_student = single["_spk"].str.startswith("s") | single["_spk"].str.contains("student")
    is_teacher = single["_spk"].str.startswith("t") | single["_spk"].str.contains("teacher")

    single["_wc"] = single[text_col].astype(str).map(_word_count)

    turn_counts = single.groupby("OBSID").agg(
        n_turns=("OBSID", "size"),
        n_student_turns=(is_student.name if hasattr(is_student, "name") else "_spk", lambda x: int(is_student.loc[x.index].sum())),
        n_teacher_turns=(is_teacher.name if hasattr(is_teacher, "name") else "_spk", lambda x: int(is_teacher.loc[x.index].sum())),
        n_words=("_wc", "sum"),
        n_student_words=("_wc", lambda x: int((x * is_student.loc[x.index].astype(int)).sum())),
        n_teacher_words=("_wc", lambda x: int((x * is_teacher.loc[x.index].astype(int)).sum())),
    ).reset_index()

    # safer computation
    turn_counts["student_turn_pct"] = turn_counts["n_student_turns"] / turn_counts["n_turns"].replace(0, np.nan)
    turn_counts["student_word_pct"] = turn_counts["n_student_words"] / turn_counts["n_words"].replace(0, np.nan)

    # ---------- Move predictions ----------
    # Paired predictions keyed by exchange_idx
    for c in ["exchange_idx"]:
        if c not in paired.columns:
            raise ValueError(f"paired_utterances missing '{c}' column. Columns: {list(paired.columns)[:30]}")

    p_student_on = _load_preds(args.pred_student_on_task, "exchange_idx")
    p_teacher_on = _load_preds(args.pred_teacher_on_task, "exchange_idx")
    p_uptake = _load_preds(args.pred_high_uptake, "exchange_idx")
    p_focus = _load_preds(args.pred_focusing_question, "exchange_idx")

    paired2 = paired[["OBSID", "exchange_idx"]].copy()
    paired2 = paired2.merge(p_student_on, on="exchange_idx", how="left", suffixes=("", "_student_on"))
    paired2 = paired2.rename(columns={"pred": "student_on_task_pred"})
    paired2 = paired2.merge(p_teacher_on, on="exchange_idx", how="left")
    paired2 = paired2.rename(columns={"pred": "teacher_on_task_pred"})
    paired2 = paired2.merge(p_uptake, on="exchange_idx", how="left")
    paired2 = paired2.rename(columns={"pred": "high_uptake_pred"})
    paired2 = paired2.merge(p_focus, on="exchange_idx", how="left")
    paired2 = paired2.rename(columns={"pred": "focusing_question_pred"})

    paired_agg = paired2.groupby("OBSID").agg(
        student_on_task=("student_on_task_pred", lambda x: float(np.nansum(x == 1))),
        teacher_on_task=("teacher_on_task_pred", lambda x: float(np.nansum(x == 1))),
        high_uptake=("high_uptake_pred", lambda x: float(np.nansum(x == 1))),
        focusing_question=("focusing_question_pred", lambda x: float(np.nansum(x == 1))),
    ).reset_index()

    # Student reasoning predictions keyed by comb_idx
    if "comb_idx" not in student_utt.columns:
        raise ValueError("student_utterances missing 'comb_idx'.")
    sr = _load_preds(args.pred_student_reasoning, "comb_idx")
    student2 = student_utt[["OBSID", "comb_idx"]].merge(sr, on="comb_idx", how="left")
    student_agg = student2.groupby("OBSID").agg(
        student_reasoning=("pred", lambda x: float(np.nansum(x == 1)))
    ).reset_index()

    # ---------- Combine ----------
    feats = seg.merge(turn_counts[["OBSID", "student_turn_pct", "student_word_pct"]], on="OBSID", how="left")
    feats = feats.merge(paired_agg, on="OBSID", how="left")
    feats = feats.merge(student_agg, on="OBSID", how="left")

    # Normalize move counts per segment
    for c in ["student_on_task", "teacher_on_task", "high_uptake", "focusing_question", "student_reasoning"]:
        feats[c] = feats[c].fillna(0.0)
        feats[f"{c}_per_seg"] = feats[c] / feats["n_segments"]

    feats.to_csv(args.out_transcript_csv, index=False)
    print(f"Wrote transcript features: {args.out_transcript_csv} ({len(feats):,} rows)")

    # Teacher-year aggregation for value-added regressions
    ty = feats.groupby(["NCTETID", "OBSYEAR"], as_index=False).mean(numeric_only=True)
    ty.to_csv(args.out_teacher_year_csv, index=False)
    print(f"Wrote teacher-year features: {args.out_teacher_year_csv} ({len(ty):,} rows)")


if __name__ == "__main__":
    main()
