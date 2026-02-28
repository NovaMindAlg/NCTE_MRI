#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd


def main():
    src = "../data/ncte_single_utterances.csv"
    dst = "../data/student_reasoning_candidates.csv"

    if not os.path.exists(src):
        raise FileNotFoundError(f"找不到输入文件: {src}")

    df = pd.read_csv(src)

    required_cols = {"speaker", "text", "comb_idx"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"输入文件缺少必要列: {missing}；当前列={list(df.columns)}")

    # 1) 只保留学生发言：speaker 包含 student，但不包含 teacher
    sp = df["speaker"].astype(str)
    is_student = sp.str.contains("student", case=False, na=False) & ~sp.str.contains("teacher", case=False, na=False)
    cand = df[is_student].copy()

    # 2) 按论文做法：过滤少于 8 个词的学生 utterance
    # 你的数据里已经有 num_words 列；如果没有就现场计算
    if "num_words" in cand.columns:
        cand = cand[cand["num_words"].fillna(0).astype(int) >= 8].copy()
    else:
        cand["__num_words"] = cand["text"].astype(str).str.split().str.len()
        cand = cand[cand["__num_words"] >= 8].copy()

    # 3) 输出给 run_classifier.py 使用：需要 comb_idx + text（列名必须叫 text）
    out = cand[["comb_idx", "text"]].dropna()
    out.to_csv(dst, index=False, encoding="utf-8")

    print(f"[OK] Saved: {dst}")
    print(f"[OK] Rows: {len(out)}")
    print("[OK] Head:")
    print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
