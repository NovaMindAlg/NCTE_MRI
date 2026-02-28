#!/usr/bin/env bash

# 0) 路径约定
DATA_DIR="../data"
CV_OUT="outputs/roberta_cv"

# 汇总 Table 4：分别出 5 个 csv，再合并成一张表
python make_table4.py --cv_dir ${CV_OUT} --train_data ${DATA_DIR}/paired_annotations.csv --label_col student_on_task --index_col exchange_idx --out_csv outputs/table4_student_on_task.csv
python make_table4.py --cv_dir ${CV_OUT} --train_data ${DATA_DIR}/paired_annotations.csv --label_col teacher_on_task --index_col exchange_idx --out_csv outputs/table4_teacher_on_task.csv
python make_table4.py --cv_dir ${CV_OUT} --train_data ${DATA_DIR}/paired_annotations.csv --label_col high_uptake --index_col exchange_idx --out_csv outputs/table4_teacher_uptake.csv
python make_table4.py --cv_dir ${CV_OUT} --train_data ${DATA_DIR}/paired_annotations.csv --label_col focusing_question --index_col exchange_idx --out_csv outputs/table4_focusing_question.csv
python make_table4.py --cv_dir ${CV_OUT} --train_data ${DATA_DIR}/student_reasoning.csv --label_col student_reasoning --index_col comb_idx --out_csv outputs/table4_student_reasoning.csv
