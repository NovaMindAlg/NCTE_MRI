#!/usr/bin/env bash
set -euo pipefail

# =========================
# Reproduce Table 5 pipeline
# =========================

# -------------------------
# 0) Inputs (NCTE transcripts repo-style paths)
# -------------------------
TRANSCRIPTS_SINGLE="../data/ncte_single_utterances.csv"        # a.k.a. single_utterances.csv
PAIRED_ANNOT="../data/paired_annotations.csv"
STUDENT_REASON_ANNOT="../data/student_reasoning.csv"

# Optional: list of OBSIDs to exclude (one per line). If none, set empty: TRANSCRIPT_ISSUES=""
TRANSCRIPT_ISSUES="../data/transcript_issues.txt"

# -------------------------
# 1) ICPSR 36095 files
# -------------------------
ICPSR_MQI_FILE="${ICPSR_MQI_FILE:-}"               # e.g. /path/to/ICPSR_36095/DS0002/36095-0002-Data.dta
ICPSR_CLASS_FILE="${ICPSR_CLASS_FILE:-}"
ICPSR_VA_FILE="${ICPSR_VA_FILE:-}"
ICPSR_TEACHER_FILE="${ICPSR_TEACHER_FILE:-}"
ICPSR_CLASSROOM_FILE="${ICPSR_CLASSROOM_FILE:-}"
ICPSR_DS0_FILE="${ICPSR_DS0_FILE:-}"

# -------------------------
# 2) Config (variable-name mapping)
# -------------------------
CONFIG_JSON="configs/table5_vars.json"

# -------------------------
# 3) Outputs (keep your existing naming convention)
# -------------------------
OUT_ROOT="outputs_make_table5"
DATA_DERIVED="$OUT_ROOT/derived_data"
PRED_ROOT="$OUT_ROOT/preds"
META_DIR="$OUT_ROOT/metadata"
FEAT_DIR="$OUT_ROOT/features"
REG_DIR="$OUT_ROOT/regressions"

mkdir -p "$DATA_DERIVED" "$PRED_ROOT" "$META_DIR" "$FEAT_DIR" "$REG_DIR"

PAIRED_UTT="$DATA_DERIVED/paired_utterances.csv"
STUDENT_UTT="$DATA_DERIVED/student_utterances.csv"

# -------------------------
# Helpers
# -------------------------
find_pred_file () {
  # Usage: find_pred_file <label> <suffix_hint>
  # Example: find_pred_file "student_on_task" "paired_utterances"
  local label="$1"
  local hint="$2"
  local root="$PRED_ROOT/$label"

  if [[ ! -d "$root" ]]; then
    echo ""
    return 0
  fi

  # Prefer the full-data prediction file (NOT split_k)
  # Pattern in run_classifier.py: "{label}_{predict_data_basename}_preds.txt"
  local f
  f=$(find "$root" -type f -name "${label}_${hint}_preds.txt" ! -name "*split_*" 2>/dev/null | sort | tail -n 1 || true)
  if [[ -n "$f" ]]; then
    echo "$f"
    return 0
  fi

  # Fallback: any preds for this label that is not split
  f=$(find "$root" -type f -name "${label}_*preds.txt" ! -name "*split_*" 2>/dev/null | sort | tail -n 1 || true)
  echo "$f"
}

need_file () {
  local p="$1"
  local msg="$2"
  if [[ -z "$p" || ! -f "$p" ]]; then
    echo "ERROR: $msg"
    echo "  Missing: $p"
    exit 1
  fi
}

# -------------------------
# [3/5] Locate prediction files (robust, no hard-coded train_size)
# -------------------------
echo "[3/5] Locate prediction files"
pred_student_on_task=$(find_pred_file "student_on_task" "paired_utterances")
pred_teacher_on_task=$(find_pred_file "teacher_on_task" "paired_utterances")
pred_high_uptake=$(find_pred_file "high_uptake" "paired_utterances")
pred_focusing_question=$(find_pred_file "focusing_question" "paired_utterances")
pred_student_reasoning=$(find_pred_file "student_reasoning" "student_utterances")

need_file "$pred_student_on_task" "student_on_task preds not found"
need_file "$pred_teacher_on_task" "teacher_on_task preds not found"
need_file "$pred_high_uptake" "high_uptake preds not found"
need_file "$pred_focusing_question" "focusing_question preds not found"
need_file "$pred_student_reasoning" "student_reasoning preds not found"

echo "  student_on_task preds: $pred_student_on_task"
echo "  teacher_on_task preds: $pred_teacher_on_task"
echo "  high_uptake preds:     $pred_high_uptake"
echo "  focusing_question:     $pred_focusing_question"
echo "  student_reasoning:     $pred_student_reasoning"

# -------------------------
# [4/5] Aggregate transcript features
# -------------------------
echo "[4/5] Aggregate transcript features"

echo "  Using aggregate_transcript_features_noicpsr.py"
python aggregate_transcript_features_noicpsr.py \
  --single_utterances "$TRANSCRIPTS_SINGLE" \
  --paired_utterances "$PAIRED_UTT" \
  --student_utterances "$STUDENT_UTT" \
  --pred_student_on_task "$pred_student_on_task" \
  --pred_teacher_on_task "$pred_teacher_on_task" \
  --pred_high_uptake "$pred_high_uptake" \
  --pred_focusing_question "$pred_focusing_question" \
  --pred_student_reasoning "$pred_student_reasoning" \
  --transcript_issues "$TRANSCRIPT_ISSUES" \
  --out_transcript_csv "$FEAT_DIR/transcript_features.csv" \
  --out_teacher_year_csv "$FEAT_DIR/teacher_year_features.csv"


# -------------------------
# [5/5] Extract ICPSR outcomes/covariates + regressions
# -------------------------
echo "[5/5] Extract outcomes/covariates from ICPSR and run regressions"

python run_table5_regressions.py \
  --transcript_features "$FEAT_DIR/transcript_features.csv" \
  --pseudo_outcomes "$META_DIR/pseudo_transcript_outcomes.csv" \
  --out_dir "$REG_DIR"

echo "Done. Outputs are in: $REG_DIR and $META_DIR"

