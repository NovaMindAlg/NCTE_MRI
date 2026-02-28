# (1) Student on Task（单句：student_text）
python run_classifier.py \
  --cv \
  --train_data=../data/paired_annotations.csv \
  --num_train_epochs=5 \
  --text_cols=student_text \
  --label_col=student_on_task \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir outputs/roberta_cv

# (2) Teacher on Task（单句：teacher_text）
python run_classifier.py \
  --cv \
  --train_data=../data/paired_annotations.csv \
  --num_train_epochs=5 \
  --text_cols=teacher_text \
  --label_col=teacher_on_task \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir outputs/roberta_cv

# (3) Teacher Uptake（双句：student_text,teacher_text）
python run_classifier.py \
  --cv \
  --train_data=../data/paired_annotations.csv \
  --num_train_epochs=5 \
  --text_cols=student_text,teacher_text \
  --label_col=high_uptake \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir outputs/roberta_cv

# (4) Focusing Question（双句）
python run_classifier.py \
  --cv \
  --train_data=../data/paired_annotations.csv \
  --num_train_epochs=5 \
  --text_cols=student_text,teacher_text \
  --label_col=focusing_question \
  --predict_index_col=exchange_idx \
  --balance_labels \
  --output_dir outputs/roberta_cv

# (5) Student Reasoning（单句：text）
python run_classifier.py \
  --cv \
  --train_data=../data/student_reasoning.csv \
  --num_train_epochs=5 \
  --text_cols=text \
  --label_col=student_reasoning \
  --predict_index_col=comb_idx \
  --balance_labels \
  --output_dir outputs/roberta_cv
