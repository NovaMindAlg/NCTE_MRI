#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build paired_utterances.csv from single_utterances.csv.

Official repo often ships paired_utterances.csv already. If you don't have it,
this script approximates it by pairing each student turn with the immediately
following teacher turn within the same OBSID transcript.

Output columns:
  - OBSID
  - exchange_idx  (unique per OBSID)
  - student_text
  - teacher_text
  - student_turn_idx
  - teacher_turn_idx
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
    ap.add_argument(
        "--teacher_speakers",
        default="T,TEACHER,TR,INSTRUCTOR",
        help="Comma-separated values treated as teacher speakers (case-insensitive).",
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
    teacher_set = {s.strip().lower() for s in args.teacher_speakers.split(",") if s.strip()}

    # Normalize speaker
    df = df.copy()
    df["_speaker_norm"] = df[speaker_col].astype(str).str.strip().str.lower()

    # Sort
    df = df.sort_values([obsid_col, turn_idx_col]).reset_index(drop=True)

    out_rows = []
    for obsid, g in df.groupby(obsid_col, sort=False):
        g = g.sort_values(turn_idx_col)
        g = g[[turn_idx_col, "_speaker_norm", text_col]].reset_index(drop=True)

        exchange = 0
        i = 0
        while i < len(g) - 1:
            spk = g.loc[i, "_speaker_norm"]
            if spk in student_set:
                # find next teacher utterance
                j = i + 1
                while j < len(g) and g.loc[j, "_speaker_norm"] not in teacher_set:
                    j += 1
                if j < len(g):
                    out_rows.append(
                        {
                            obsid_col: obsid,
                            "exchange_idx": f"{obsid}_{exchange}",
                            "student_text": str(g.loc[i, text_col]),
                            "teacher_text": str(g.loc[j, text_col]),
                            "student_turn_idx": int(g.loc[i, turn_idx_col]),
                            "teacher_turn_idx": int(g.loc[j, turn_idx_col]),
                        }
                    )
                    exchange += 1
                    i = j + 1
                    continue
            i += 1

    out = pd.DataFrame(out_rows)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(out):,} paired exchanges to {args.out_csv}")


if __name__ == "__main__":
    main()
