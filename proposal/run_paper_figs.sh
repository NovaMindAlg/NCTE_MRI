#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_paper_figs.sh outputs_mechanism 6-exp2.tex
# or:
#   bash run_paper_figs.sh

OUT_DIR="${1:-outputs_mechanism}"
EXP2_TEX="${2:-6-exp2.tex}"

EXPORT_DIR="corrected_figure_data"
IMG_DIR="figures_mechanism_paper"
LOG_DIR="logs_mechanism"

python3 select_and_export_paper_fig_data.py \
  --out_dir "${OUT_DIR}" \
  --exp2_tex "${EXP2_TEX}" \
  --export_dir "${EXPORT_DIR}" \
  --img_dir "${IMG_DIR}" \
  --log_dir "${LOG_DIR}" \
  --Ks "1,2,3,5"
