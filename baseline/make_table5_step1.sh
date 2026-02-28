#!/usr/bin/env bash
set -euo pipefail

# =========================
# Reproduce Table 5 (transcript-level correlations with outcomes)
# =========================

# ICPSR 36095 data files must be downloaded separately.
# For .sav/.zsav, pandas.read_spss requires: pip install pyreadstat

# -------------------------
# 0) Input paths (transcripts repo)
# -------------------------
TRANSCRIPTS_SINGLE="../data/ncte_single_utterances.csv"        # a.k.a. ncte_single_utterances.csv
PAIRED_ANNOT="../data/paired_annotations.csv"
STUDENT_REASON_ANNOT="../data/student_reasoning.csv"

# Optional: a text file listing transcript IDs (OBSID) to exclude (one per line)
# If you don't have it, set to empty string: TRANSCRIPT_ISSUES=""
TRANSCRIPT_ISSUES="../data/transcript_issues.txt"

# # -------------------------
# # 2) Config (variable-name mapping)
# # -------------------------
CONFIG_JSON="configs/table5_vars.json"

# -------------------------
# 3) Outputs
# -------------------------
OUT_ROOT="outputs_make_table5"
DATA_DERIVED="$OUT_ROOT/derived_data"
PRED_ROOT="$OUT_ROOT/preds"
META_DIR="$OUT_ROOT/metadata"
FEAT_DIR="$OUT_ROOT/features"
REG_DIR="$OUT_ROOT/regressions"
# mkdir -p "$DATA_DERIVED" "$PRED_ROOT" "$META_DIR" "$FEAT_DIR" "$REG_DIR"

PAIRED_UTT="$DATA_DERIVED/paired_utterances.csv"
STUDENT_UTT="$DATA_DERIVED/student_utterances.csv"

echo "[1/5] Build paired_utterances.csv and student_utterances.csv"
python ../utils_dataset/make_paired_utterances.py \
  --single_utterances "$TRANSCRIPTS_SINGLE" \
  --out_csv "$PAIRED_UTT"

python ../utils_dataset/make_student_utterances.py \
  --single_utterances "$TRANSCRIPTS_SINGLE" \
  --out_csv "$STUDENT_UTT"

echo "[2/5] Train + predict discourse move classifiers (RoBERTa)"
# (a) student_on_task
python run_classifier.py \
  --cv \
  --train_data="$PAIRED_ANNOT" \
  --num_train_epochs=5 \
  --text_cols=student_text \
  --label_col=student_on_task \
  --predict \
  --predict_data="$PAIRED_UTT" \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir="$PRED_ROOT/student_on_task"

# (b) teacher_on_task
python run_classifier.py \
  --cv \
  --train_data="$PAIRED_ANNOT" \
  --num_train_epochs=5 \
  --text_cols=teacher_text \
  --label_col=teacher_on_task \
  --predict \
  --predict_data="$PAIRED_UTT" \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir="$PRED_ROOT/teacher_on_task"

# (c) high_uptake
python run_classifier.py \
  --cv \
  --train_data="$PAIRED_ANNOT" \
  --num_train_epochs=5 \
  --text_cols=student_text,teacher_text \
  --label_col=high_uptake \
  --predict \
  --predict_data="$PAIRED_UTT" \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir="$PRED_ROOT/high_uptake"

# (d) focusing_question
python run_classifier.py \
  --cv \
  --train_data="$PAIRED_ANNOT" \
  --num_train_epochs=5 \
  --text_cols=student_text,teacher_text \
  --label_col=focusing_question \
  --predict \
  --predict_data="$PAIRED_UTT" \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir="$PRED_ROOT/focusing_question"

# (e) student_reasoning
python run_classifier.py \
  --cv \
  --train_data="$STUDENT_REASON_ANNOT" \
  --num_train_epochs=5 \
  --text_cols=text \
  --label_col=student_reasoning \
  --predict \
  --predict_data="$STUDENT_UTT" \
  --predict_index_col=comb_idx \
  --balance_labels \
  --output_dir="$PRED_ROOT/student_reasoning"

echo "[3/5] Locate prediction files"
pred_student_on_task=$(ls "$PRED_ROOT/student_on_task"/student_on_task_train_size=3928/student_on_task_paired_utterances_preds.txt | head -n 1)
pred_teacher_on_task=$(ls "$PRED_ROOT/teacher_on_task"/teacher_on_task_train_size=4008/teacher_on_task_paired_utterances_preds.txt | head -n 1)
pred_high_uptake=$(ls "$PRED_ROOT/high_uptake"/high_uptake_train_size=3070/high_uptake_paired_utterances_preds.txt | head -n 1)
pred_focusing_question=$(ls "$PRED_ROOT/focusing_question"/focusing_question_train_size=3978/focusing_question_paired_utterances_preds.txt | head -n 1)
pred_student_reasoning=$(ls "$PRED_ROOT/student_reasoning"/student_reasoning_train_size=3160/student_reasoning_student_utterances_preds.txt | head -n 1)

echo "  student_on_task preds: $pred_student_on_task"
echo "  teacher_on_task preds: $pred_teacher_on_task"
echo "  high_uptake preds:     $pred_high_uptake"
echo "  focusing_question:     $pred_focusing_question"
echo "  student_reasoning:     $pred_student_reasoning"

