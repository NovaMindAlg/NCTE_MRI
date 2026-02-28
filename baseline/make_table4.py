# scripts/make_table4.py
import argparse, os, re, glob
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_preds(pred_path: str):
    df = pd.read_csv(pred_path, sep="\t")
    # header: index_col \t pred
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv_dir", required=True, help="e.g., outputs/roberta_cv")
    ap.add_argument("--train_data", required=True, help="../data/paired_annotations.csv or student_reasoning.csv")
    ap.add_argument("--label_col", required=True)
    ap.add_argument("--index_col", required=True)
    ap.add_argument("--out_csv", default="outputs/table4.csv")
    args = ap.parse_args()

    gold = pd.read_csv(args.train_data)
    gold = gold[~gold[args.label_col].isna()][[args.index_col, args.label_col]].copy()
    gold[args.label_col] = gold[args.label_col].astype(int)

    base = os.path.splitext(os.path.basename(args.train_data))[0]
    pat = os.path.join(args.cv_dir, "**", f"{args.label_col}_{base}_split_*_preds.txt")
    files = sorted(glob.glob(pat, recursive=True))
    if not files:
        raise FileNotFoundError(f"Cannot find preds with pattern: {pat}")

    rows = []
    for fp in files:
        m = re.search(r"_split_(\d+)_preds\.txt$", fp)
        fold = int(m.group(1)) if m else -1
        pred = load_preds(fp)
        pred = pred.rename(columns={pred.columns[0]: args.index_col})
        merged = gold.merge(pred, on=args.index_col, how="inner")
        y_true = merged[args.label_col].astype(int).tolist()
        y_pred = merged["pred"].astype(int).tolist()

        rows.append({
            "label": args.label_col,
            "fold": fold,
            "n": len(merged),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "pred_file": fp,
        })

    df = pd.DataFrame(rows).sort_values(["label", "fold"])
    avg = df[["accuracy","precision","recall","f1"]].mean().to_dict()
    avg_row = {"label": args.label_col, "fold": "mean", "n": df["n"].sum(), **avg, "pred_file": ""}
    out = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out)

if __name__ == "__main__":
    main()
