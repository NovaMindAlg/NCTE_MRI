#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


OUTCOMES: List[Tuple[str, int]] = [
    ("value_added_scores", 523),
    ("math_instruction_quality", 1557),
    ("instructional_dialogue", 1554),
    ("teacher_sensitivity", 1554),
    ("regard_for_student_perspectives", 1554),
    ("positive_climate", 1554),
]

FEATURES: List[str] = [
    "student_on_task",
    "teacher_on_task",
    "teacher_uptake",
    "focusing_question",
    "student_reasoning",
    "student_turn_pct",
    "student_word_pct",
]

DISPLAY_FEATURE: Dict[str, str] = {
    "student_on_task": "Student on Task",
    "teacher_on_task": "Teacher on Task",
    "teacher_uptake": "Teacher Uptake",
    "focusing_question": "Focusing Question",
    "student_reasoning": "Student Reasoning",
    "student_turn_pct": "Student Turn %",
    "student_word_pct": "Student Word %",
}

DISPLAY_OUTCOME: Dict[str, str] = {
    "value_added_scores": "Value Added Scores",
    "math_instruction_quality": "Math Instruction Quality",
    "instructional_dialogue": "Instructional Dialogue",
    "teacher_sensitivity": "Teacher Sensitivity",
    "regard_for_student_perspectives": "Regard for Student Perspectives",
    "positive_climate": "Positive Climate",
}


def ols_beta_se(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    n = x.shape[0]
    x = x.astype(float)
    y = y.astype(float)

    x = x - x.mean()
    y = y - y.mean()
    sxx = float(np.dot(x, x))
    beta = float(np.dot(x, y) / sxx)
    resid = y - beta * x
    rss = float(np.dot(resid, resid))
    mse = rss / (n - 2)
    se = math.sqrt(mse / sxx)
    return beta, se, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript_features", required=True)
    ap.add_argument("--pseudo_outcomes", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_md = os.path.join(args.out_dir, "table5_pseudo.md")
    out_csv = os.path.join(args.out_dir, "table5_pseudo.csv")

    Xdf = pd.read_csv(args.transcript_features)
    Ydf = pd.read_csv(args.pseudo_outcomes)

    df = Xdf.merge(Ydf, on="obsid", how="inner")

    headers = ["Feature"] + [DISPLAY_OUTCOME[o] for o, _ in OUTCOMES]
    aligns = [":------------------"] + [":---------------------" for _ in OUTCOMES]

    lines: List[str] = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(aligns) + "|")

    # store also to csv
    rows_for_csv: List[List[str]] = []

    for feat in FEATURES:
        row_disp = [DISPLAY_FEATURE.get(feat, feat)]
        for outcome_name, _n in OUTCOMES:
            sub = df[np.isfinite(df[outcome_name].values) & np.isfinite(df[feat].values)].copy()
            x = sub[feat].to_numpy(dtype=float)
            y = sub[outcome_name].to_numpy(dtype=float)
            b, se, n = ols_beta_se(x, y)
            row_disp.append(f"{b:.3f} ({se:.3f})")
        lines.append("| " + " | ".join(row_disp) + " |")
        rows_for_csv.append(row_disp)

    # Observations row
    obs_row = ["Observations"]
    for outcome_name, _n in OUTCOMES:
        sub = df[np.isfinite(df[outcome_name].values)].copy()
        obs_row.append(str(sub.shape[0]))
    lines.append("| " + " | ".join(obs_row) + " |")

    md = "\n".join(lines) + "\n"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows_for_csv:
            w.writerow(r)
        w.writerow(obs_row)

    print(md)
    print(f"[OK] wrote: {out_md}")
    print(f"[OK] wrote: {out_csv}")


if __name__ == "__main__":
    main()
