#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build student_utterances.csv from single_utterances.csv.

Used to run the student_reasoning classifier on all student utterances.

Output columns:
  - OBSID
  - comb_idx   (unique id per utterance; matches official training index style)
  - turn_idx
  - text
"""

from __future__ import annotations

import argparse
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single_utterances", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--obsid_col", default="OBSID")
    ap.add_argument("--turn_idx_col", default="turn_idx")
    ap.add_argument("--speaker_col", default="speaker")
    ap.add_argument("--text_col", default="text")
    ap.add_argument(
        "--student_speakers",
        default="S,STUDENT,STU,STU1,STU2,STUDENTS",
        help="Comma-separated values treated as student speakers (case-insensitive).",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.single_utterances)

    obsid_col = args.obsid_col
    turn_idx_col = args.turn_idx_col
    speaker_col = args.speaker_col
    text_col = args.text_col

    for col in [obsid_col, turn_idx_col, speaker_col, text_col]:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {args.single_utterances}. Available: {list(df.columns)[:30]}")

    student_set = {s.strip().lower() for s in args.student_speakers.split(",") if s.strip()}

    df = df.copy()
    df["_speaker_norm"] = df[speaker_col].astype(str).str.strip().str.lower()
    df = df[df["_speaker_norm"].isin(student_set)].copy()

    df = df.sort_values([obsid_col, turn_idx_col]).reset_index(drop=True)
    df["comb_idx"] = df.apply(lambda r: f"{r[obsid_col]}_{int(r[turn_idx_col])}", axis=1)

    out = df[[obsid_col, "comb_idx", turn_idx_col, text_col]].rename(columns={text_col: "text"})
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(out):,} student utterances to {args.out_csv}")


if __name__ == "__main__":
    main()
