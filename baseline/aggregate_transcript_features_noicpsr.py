#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Aggregate transcript-level X from model predictions.

"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, List, Dict

import numpy as np
import pandas as pd


# -----------------------------
# Column detection helpers
# -----------------------------
def _norm_cols(df: pd.DataFrame) -> Dict[str, str]:
    """Return mapping: normalized_name -> original_name"""
    mapping = {}
    for c in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower())
        mapping[key] = c
    return mapping


def _pick_col(df: pd.DataFrame, candidates: Iterable[str], required: bool, what: str) -> Optional[str]:
    m = _norm_cols(df)
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]+", "_", str(cand).strip().lower())
        if key in m:
            return m[key]
    if required:
        raise ValueError(f"Cannot find required column for {what}. Tried: {list(candidates)}. "
                         f"Available columns: {list(df.columns)}")
    return None


def _coerce_obsid(x) -> str:
    # keep as string to avoid losing leading zeros in rare cases
    if pd.isna(x):
        return ""
    return str(int(x)) if isinstance(x, (int, np.integer, float, np.floating)) and float(x).is_integer() else str(x)


def _load_issues(path: str) -> set[str]:
    if not path:
        return set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            obs = {_coerce_obsid(line.strip()) for line in f if line.strip()}
        return {o for o in obs if o}
    except FileNotFoundError:
        return set()


def _infer_is_student(speaker_series: pd.Series) -> pd.Series:
    """
    Infer student/teacher from a speaker/role column.
    Accept common patterns:
      - 'student', 'teacher'
      - 'S', 'T'
      - 'STUDENT', 'TEACHER'
      - 'pupil', etc.
    If cannot infer reliably, raise.
    """
    s = speaker_series.astype(str).str.strip().str.lower()

    # quick checks
    uniq = set(s.dropna().unique().tolist())
    if len(uniq) == 0:
        raise ValueError("Speaker column is empty; cannot infer student/teacher.")

    # heuristics: contains 'student' / 'teacher'
    has_student = any("student" in u or u in {"s", "stu"} for u in uniq)
    has_teacher = any("teacher" in u or u in {"t", "tea", "instr", "instructor"} for u in uniq)

    if has_student and has_teacher:
        return s.apply(lambda x: ("student" in x) or (x in {"s", "stu"}) or ("pupil" in x))

    # another common scheme: numeric codes (0/1), but unknown mapping
    # if it's only {0,1}, assume 1=teacher? 1=student? ambiguous -> refuse
    if uniq.issubset({"0", "1"}):
        raise ValueError("Speaker column looks binary {0,1} but mapping is ambiguous. "
                         "Please convert it to 'student'/'teacher' labels before running.")

    # if only one type, still okay (rare): treat non-teacher as student?
    if has_student and not has_teacher:
        return s.apply(lambda x: ("student" in x) or (x in {"s", "stu"}) or ("pupil" in x))
    if has_teacher and not has_student:
        # no student turns -> all false
        return pd.Series([False] * len(s), index=s.index)

    raise ValueError(f"Cannot infer student/teacher from speaker values: {sorted(list(uniq))[:30]} ...")


def _word_count(text_series: pd.Series) -> pd.Series:
    t = text_series.fillna("").astype(str)
    # simple whitespace tokenization (consistent & robust)
    return t.apply(lambda x: 0 if not x.strip() else len(x.strip().split()))


# -----------------------------
# Prediction loading
# -----------------------------
@dataclass
class PredFile:
    path: str
    index_col: str  # the column name in the preds file
    value_col: str  # 'pred' or 'prob' if you later add probs


def load_pred_tsv(path: str) -> PredFile:
    """
    run_classifier.py writes TSV with header: <index>\tpred
    Future-proof: if later you add 'prob', this loader will prefer 'prob' if present.
    """
    df = pd.read_csv(path, sep="\t")
    cols = list(df.columns)

    if len(cols) < 2:
        raise ValueError(f"Pred file {path} has unexpected columns: {cols}")

    index_col = cols[0]
    # prefer prob if exists, else pred
    value_col = "prob" if "prob" in df.columns else "pred"
    return PredFile(path=path, index_col=index_col, value_col=value_col)


def read_pred_df(pred: PredFile) -> pd.DataFrame:
    df = pd.read_csv(pred.path, sep="\t")
    df = df[[pred.index_col, pred.value_col]].copy()
    df = df.rename(columns={pred.index_col: "idx", pred.value_col: "score"})
    df["idx"] = df["idx"].astype(str)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df.dropna(subset=["idx", "score"])


# -----------------------------
# Main aggregation
# -----------------------------
def compute_student_talk_features(single_df: pd.DataFrame) -> pd.DataFrame:
    obsid_col = _pick_col(single_df, ["OBSID", "obsid"], required=True, what="OBSID")
    teacher_col = _pick_col(single_df, ["NCTETID", "nctetid", "teacher_id", "teacherid"], required=False, what="Teacher ID")
    year_col = _pick_col(single_df, ["OBSYEAR", "obsyear", "year", "obs_year"], required=False, what="Year")
    speaker_col = _pick_col(single_df, ["speaker", "speaker_type", "speaker_role", "role", "speaker_label"], required=True, what="Speaker/role")
    text_col = _pick_col(single_df, ["text", "utterance", "transcript", "content"], required=True, what="Utterance text")

    df = single_df.copy()
    df[obsid_col] = df[obsid_col].apply(_coerce_obsid)
    df = df[df[obsid_col] != ""]

    is_student = _infer_is_student(df[speaker_col])
    wc = _word_count(df[text_col])

    df["_is_student"] = is_student.astype(int)
    df["_wc"] = wc.astype(int)

    agg = df.groupby(obsid_col).agg(
        n_turns=(obsid_col, "size"),
        n_student_turns=("_is_student", "sum"),
        n_words=("_wc", "sum"),
        n_student_words=("_wc", lambda x: int(np.sum(x[df.loc[x.index, "_is_student"] == 1]))),
    ).reset_index()

    agg["student_turn_pct"] = agg["n_student_turns"] / agg["n_turns"].replace(0, np.nan)
    agg["student_word_pct"] = agg["n_student_words"] / agg["n_words"].replace(0, np.nan)

    # attach teacher/year (first non-null per transcript)
    meta_cols = {}
    if teacher_col is not None:
        meta_cols["teacher_id"] = teacher_col
    if year_col is not None:
        meta_cols["year"] = year_col

    if meta_cols:
        meta = (
            df.groupby(obsid_col)
            .agg({v: "first" for v in meta_cols.values()})
            .reset_index()
            .rename(columns={meta_cols.get("teacher_id", ""): "teacher_id",
                             meta_cols.get("year", ""): "year"})
        )
        agg = agg.merge(meta, on=obsid_col, how="left")
    else:
        agg["teacher_id"] = np.nan
        agg["year"] = np.nan

    # standardize column name
    agg = agg.rename(columns={obsid_col: "obsid"})

    return agg


def aggregate_from_paired(
    paired_df: pd.DataFrame,
    pred_path: str,
    feature_name: str,
) -> pd.DataFrame:
    obsid_col = _pick_col(paired_df, ["OBSID", "obsid"], required=True, what="OBSID in paired_utterances")
    exch_col = _pick_col(paired_df, ["exchange_idx", "EXCHANGE_IDX", "exchangeid"], required=True, what="exchange_idx in paired_utterances")

    df = paired_df.copy()
    df[obsid_col] = df[obsid_col].apply(_coerce_obsid)
    df[exch_col] = df[exch_col].astype(str)

    pred = load_pred_tsv(pred_path)
    pred_df = read_pred_df(pred)

    merged = df[[obsid_col, exch_col]].merge(
        pred_df, left_on=exch_col, right_on="idx", how="left"
    )
    # mean score per transcript
    out = (
        merged.groupby(obsid_col)["score"]
        .mean()
        .reset_index()
        .rename(columns={obsid_col: "obsid", "score": feature_name})
    )
    return out


def aggregate_from_student_utterances(
    stu_df: pd.DataFrame,
    pred_path: str,
    feature_name: str,
) -> pd.DataFrame:
    obsid_col = _pick_col(stu_df, ["OBSID", "obsid"], required=True, what="OBSID in student_utterances")
    comb_col = _pick_col(stu_df, ["comb_idx", "COMB_IDX", "combidx"], required=True, what="comb_idx in student_utterances")

    df = stu_df.copy()
    df[obsid_col] = df[obsid_col].apply(_coerce_obsid)
    df[comb_col] = df[comb_col].astype(str)

    pred = load_pred_tsv(pred_path)
    pred_df = read_pred_df(pred)

    merged = df[[obsid_col, comb_col]].merge(
        pred_df, left_on=comb_col, right_on="idx", how="left"
    )

    out = (
        merged.groupby(obsid_col)["score"]
        .mean()
        .reset_index()
        .rename(columns={obsid_col: "obsid", "score": feature_name})
    )
    return out


def maybe_compute_responsiveness(
    paired_df: pd.DataFrame,
    pred_high_uptake_path: str,
    pred_focusing_path: str,
    pred_student_reasoning_path: str,
) -> pd.DataFrame:
    """
    Try to compute mechanism indices like:
      R1 = P(high_uptake | student_reasoning)
      R2 = P(focusing_question | student_reasoning)

    This requires paired_utterances to have a column that maps the student turn
    to the same key used by student_reasoning preds (comb_idx), e.g. 'student_comb_idx'.

    If mapping column is absent, return empty df (no error).
    """
    obsid_col = _pick_col(paired_df, ["OBSID", "obsid"], required=True, what="OBSID in paired_utterances")
    exch_col = _pick_col(paired_df, ["exchange_idx", "EXCHANGE_IDX", "exchangeid"], required=True, what="exchange_idx in paired_utterances")

    # best-case mapping column
    student_comb_col = _pick_col(
        paired_df,
        ["student_comb_idx", "student_combidx", "student_id", "student_turn_comb_idx"],
        required=False,
        what="student comb_idx mapping in paired_utterances",
    )
    if student_comb_col is None:
        # can't compute conditionals without mapping
        return pd.DataFrame({"obsid": [], "uptake_given_reasoning": [], "focusing_given_reasoning": [], "missed_uptake_given_reasoning": []})

    df = paired_df.copy()
    df[obsid_col] = df[obsid_col].apply(_coerce_obsid)
    df[exch_col] = df[exch_col].astype(str)
    df[student_comb_col] = df[student_comb_col].astype(str)

    # load preds
    pu = read_pred_df(load_pred_tsv(pred_high_uptake_path)).rename(columns={"score": "_uptake"})
    pf = read_pred_df(load_pred_tsv(pred_focusing_path)).rename(columns={"score": "_focus"})
    pr = read_pred_df(load_pred_tsv(pred_student_reasoning_path)).rename(columns={"score": "_reason"})

    merged = df[[obsid_col, exch_col, student_comb_col]].merge(pu, left_on=exch_col, right_on="idx", how="left")
    merged = merged.merge(pf, left_on=exch_col, right_on="idx", how="left", suffixes=("", "_f"))
    merged = merged.merge(pr, left_on=student_comb_col, right_on="idx", how="left", suffixes=("", "_r"))

    # reasoning is defined on student turns; keep those with reason score observed
    # We treat reasoning "event" as (_reason >= 0.5) if probs later exist, else hard 0/1.
    # For current hard preds, it's 0/1 already.
    merged["_reason_event"] = (merged["_reason"] >= 0.5).astype(int)

    def _cond_mean(x: pd.DataFrame, col: str) -> float:
        sub = x[x["_reason_event"] == 1]
        if len(sub) == 0:
            return np.nan
        return float(np.nanmean(sub[col].values))

    out = []
    for obsid, g in merged.groupby(obsid_col):
        uptake = _cond_mean(g, "_uptake")
        focus = _cond_mean(g, "_focus")
        out.append(
            {
                "obsid": obsid,
                "uptake_given_reasoning": uptake,
                "focusing_given_reasoning": focus,
                "missed_uptake_given_reasoning": (np.nan if pd.isna(uptake) else (1.0 - uptake)),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single_utterances", type=str, required=True)
    ap.add_argument("--paired_utterances", type=str, required=True)
    ap.add_argument("--student_utterances", type=str, required=True)

    ap.add_argument("--pred_student_on_task", type=str, required=True)
    ap.add_argument("--pred_teacher_on_task", type=str, required=True)
    ap.add_argument("--pred_high_uptake", type=str, required=True)
    ap.add_argument("--pred_focusing_question", type=str, required=True)
    ap.add_argument("--pred_student_reasoning", type=str, required=True)

    ap.add_argument("--transcript_issues", type=str, default="")
    ap.add_argument("--out_transcript_csv", type=str, required=True)
    ap.add_argument("--out_teacher_year_csv", type=str, required=True)

    args = ap.parse_args()

    issues = _load_issues(args.transcript_issues)

    single_df = pd.read_csv(args.single_utterances)
    paired_df = pd.read_csv(args.paired_utterances)
    student_df = pd.read_csv(args.student_utterances)

    # base: student talk features from single utterances
    base = compute_student_talk_features(single_df)

    # exclude bad transcripts if provided
    if issues:
        base = base[~base["obsid"].isin(issues)].copy()

    # discourse features
    f_student_on_task = aggregate_from_paired(paired_df, args.pred_student_on_task, "student_on_task")
    f_teacher_on_task = aggregate_from_paired(paired_df, args.pred_teacher_on_task, "teacher_on_task")
    f_teacher_uptake = aggregate_from_paired(paired_df, args.pred_high_uptake, "teacher_uptake")
    f_focusing = aggregate_from_paired(paired_df, args.pred_focusing_question, "focusing_question")
    f_reasoning = aggregate_from_student_utterances(student_df, args.pred_student_reasoning, "student_reasoning")

    # merge all into transcript_features
    out = base.merge(f_student_on_task, on="obsid", how="left")
    out = out.merge(f_teacher_on_task, on="obsid", how="left")
    out = out.merge(f_teacher_uptake, on="obsid", how="left")
    out = out.merge(f_focusing, on="obsid", how="left")
    out = out.merge(f_reasoning, on="obsid", how="left")

    # mechanism indices (optional; supports your future "responsiveness" research)
    mech = maybe_compute_responsiveness(
        paired_df=paired_df,
        pred_high_uptake_path=args.pred_high_uptake,
        pred_focusing_path=args.pred_focusing_question,
        pred_student_reasoning_path=args.pred_student_reasoning,
    )
    if len(mech) > 0:
        out = out.merge(mech, on="obsid", how="left")

    # reorder a bit (keep safe if teacher/year missing)
    preferred = [
        "obsid", "teacher_id", "year",
        "student_on_task", "teacher_on_task", "teacher_uptake", "focusing_question", "student_reasoning",
        "student_turn_pct", "student_word_pct",
        "uptake_given_reasoning", "focusing_given_reasoning", "missed_uptake_given_reasoning",
        "n_turns", "n_words", "n_student_turns", "n_student_words",
    ]
    cols = [c for c in preferred if c in out.columns] + [c for c in out.columns if c not in preferred]
    out = out[cols]

    # write transcript features
    out.to_csv(args.out_transcript_csv, index=False)

    # teacher-year aggregation (for VA-style analyses)
    # If year is missing, we still group by teacher_id alone.
    feat_cols = [
        "student_on_task",
        "teacher_on_task",
        "teacher_uptake",
        "focusing_question",
        "student_reasoning",
        "student_turn_pct",
        "student_word_pct",
        "uptake_given_reasoning",
        "focusing_given_reasoning",
        "missed_uptake_given_reasoning",
    ]
    feat_cols = [c for c in feat_cols if c in out.columns]

    # pick grouping keys
    group_keys = []
    if "teacher_id" in out.columns:
        group_keys.append("teacher_id")
    if "year" in out.columns:
        group_keys.append("year")
    if not group_keys:
        # worst-case fallback: aggregate nothing (but still create file)
        ty = pd.DataFrame()
    else:
        ty = (
            out.groupby(group_keys)
            .agg(
                n_transcripts=("obsid", "nunique"),
                **{c: (c, "mean") for c in feat_cols},
            )
            .reset_index()
        )

    ty.to_csv(args.out_teacher_year_csv, index=False)

    print(f"[OK] wrote: {args.out_transcript_csv}")
    print(f"[OK] wrote: {args.out_teacher_year_csv}")
    if issues:
        print(f"[Info] excluded {len(issues)} transcripts from transcript_issues")


if __name__ == "__main__":
    main()
