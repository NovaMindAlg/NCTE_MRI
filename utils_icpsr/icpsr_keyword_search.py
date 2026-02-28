#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Search an ICPSR data file for variables whose *names or labels* match keywords.

Supports: .dta, .sav/.zsav, .csv
For .dta and .sav, uses pyreadstat to read variable labels when available.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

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


def _extract_labels(path: str) -> Dict[str, str]:
    """Return {col_name: variable_label} when possible."""
    ext = os.path.splitext(path)[1].lower()
    try:
        import pyreadstat  # type: ignore
    except Exception:
        return {}

    try:
        if ext == ".dta":
            _, meta = pyreadstat.read_dta(path, metadataonly=True)
            # meta.column_labels: list aligned with meta.column_names
            return dict(zip(meta.column_names, meta.column_labels))
        if ext in (".sav", ".zsav"):
            _, meta = pyreadstat.read_sav(path, metadataonly=True)
            return dict(zip(meta.column_names, meta.column_labels))
    except Exception:
        return {}

    return {}


def _match_keywords(name: str, label: str, keywords: List[str]) -> bool:
    hay = (name or "") + " " + (label or "")
    hay = hay.lower()
    return any(k.lower() in hay for k in keywords)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--keywords", nargs="+", required=True)
    args = ap.parse_args()

    df = _read_any(args.file)
    labels = _extract_labels(args.file)

    hits: List[Tuple[str, str]] = []
    for c in df.columns:
        lab = labels.get(c, "")
        if _match_keywords(str(c), str(lab), args.keywords):
            hits.append((c, lab))

    if not hits:
        print("No matches.")
        return

    print(f"Matched {len(hits)} variables in {args.file}:")
    for c, lab in hits:
        if lab:
            print(f"- {c}: {lab}")
        else:
            print(f"- {c}")


if __name__ == "__main__":
    main()
