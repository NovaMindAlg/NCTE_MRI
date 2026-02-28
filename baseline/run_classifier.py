import os
import logging
import warnings
from argparse import ArgumentParser
from sys import exit

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn import functional as F
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import KFold, train_test_split
from scipy.stats import pearsonr, spearmanr
from tqdm.auto import tqdm

from modelscope import snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

CUSTOM_MODEL_PATH = os.path.abspath("../roberta_base")

# ModelScope 上的常用镜像映射
_MODELSCOPE_ID_MAP = {
    "roberta-base": "AI-ModelScope/roberta-base",
}


def _is_valid_roberta_dir(path: str) -> bool:
    """
    判断一个目录是否满足 Transformers 加载 RoBERTa 所需的最低文件集。
    满足：
      - config.json
      - 权重文件：pytorch_model.bin 或 model.safetensors
      - tokenizer 相关：vocab.json + merges.txt（RoBERTa 的 BPE）
        （额外 tokenizer_config.json / special_tokens_map.json 有则更好，但不强制）
    """
    if not path or (not os.path.isdir(path)):
        return False

    config_ok = os.path.isfile(os.path.join(path, "config.json"))
    weights_ok = (
        os.path.isfile(os.path.join(path, "pytorch_model.bin"))
        or os.path.isfile(os.path.join(path, "model.safetensors"))
    )
    vocab_ok = os.path.isfile(os.path.join(path, "vocab.json"))
    merges_ok = os.path.isfile(os.path.join(path, "merges.txt"))

    return config_ok and weights_ok and vocab_ok and merges_ok


def _find_valid_roberta_dir(root: str, max_depth: int = 3) -> str:
    """
    在 root 下查找一个可用的 roberta 模型目录。
    兼容两种情况：
      1) root 本身就是模型目录（包含 config/weights/tokenizer）
      2) root 是缓存根目录，实际模型在其子目录里
    """
    if _is_valid_roberta_dir(root):
        return root

    # 限制深度的 walk，避免遍历过慢
    root = os.path.abspath(root)
    root_depth = root.rstrip(os.sep).count(os.sep)

    for cur_dir, dirnames, filenames in os.walk(root):
        cur_depth = cur_dir.rstrip(os.sep).count(os.sep) - root_depth
        if cur_depth > max_depth:
            # 不再深入更深层
            dirnames[:] = []
            continue

        if _is_valid_roberta_dir(cur_dir):
            return cur_dir

    return ""


def _resolve_model_to_local_path(model_name_or_path: str) -> str:
    """
    把传入的 HuggingFace 名称/ModelScope 名称/本地路径，统一解析成“本地可加载路径”。

    规则：
    - 若传入是本地目录：如果目录本身/其子目录有可用 roberta 文件，则直接返回找到的目录
    - 若传入是 'roberta-base'：优先检查 CUSTOM_MODEL_PATH 是否已有可用内容，若有则直接用
    - 否则才用 ModelScope snapshot_download 下载到 CUSTOM_MODEL_PATH，并返回最终可用目录
    """
    if model_name_or_path is None:
        raise ValueError("model is None")

    # 1) 已经是本地目录：直接找可用目录
    if os.path.isdir(model_name_or_path):
        found = _find_valid_roberta_dir(model_name_or_path)
        if found:
            return found
        # 如果是目录但不满足 roberta 必要文件，继续走下载逻辑（有些人会传空目录）

    # 2) 如果用户传的是 roberta-base：先用指定的 CUSTOM_MODEL_PATH 判断是否已具备文件
    if model_name_or_path in _MODELSCOPE_ID_MAP or model_name_or_path == "roberta-base":
        found = _find_valid_roberta_dir(CUSTOM_MODEL_PATH)
        if found:
            return found

    # 3) 不满足则下载：把 HF 名称映射到 ModelScope 的 model_id
    ms_id = _MODELSCOPE_ID_MAP.get(model_name_or_path, model_name_or_path)

    os.makedirs(CUSTOM_MODEL_PATH, exist_ok=True)

    # 下载到指定路径（cache_dir 指向 CUSTOM_MODEL_PATH）
    downloaded_dir = snapshot_download(model_id=ms_id, cache_dir=CUSTOM_MODEL_PATH)

    # downloaded_dir 可能是模型目录，也可能是缓存根目录；都做一次查找兜底
    found = _find_valid_roberta_dir(downloaded_dir)
    if found:
        return found

    found = _find_valid_roberta_dir(CUSTOM_MODEL_PATH)
    if found:
        return found

    # 兜底：如果仍找不到，就返回 snapshot_download 的结果（让上层报错更直观）
    return downloaded_dir


def _load_tokenizer(model_name_or_path: str):
    local_path = _resolve_model_to_local_path(model_name_or_path)
    tok = AutoTokenizer.from_pretrained(local_path, use_fast=True, local_files_only=True)
    return tok, local_path


def _load_model_for_seqcls(model_name_or_path: str, num_labels: int):
    local_path = _resolve_model_to_local_path(model_name_or_path)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        local_path,
        num_labels=num_labels,
        local_files_only=True,
    )
    return mdl, local_path


# from transformers import AutoTokenizer, AutoModel

# # ✅ 从本地路径加载（避免再次联网）
# tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)
# model = AutoModel.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)


warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


# ======== 自定义指标 ========

def pearson_corr(preds, labels):
    return pearsonr(preds, labels)[0]


def spearman_corr(preds, labels):
    return spearmanr(preds, labels)[0]


def accuracy(preds, labels):
    return sum([p == l for p, l in zip(preds, labels)]) / len(labels)


def precision(preds, labels):
    return precision_score(y_true=labels, y_pred=preds)


def recall(preds, labels):
    return recall_score(y_true=labels, y_pred=preds)


def f1(preds, labels):
    return f1_score(y_true=labels, y_pred=preds)


# ======== Dataset 封装 ========

class TextClassificationDataset(Dataset):
    def __init__(self, df, tokenizer, text_cols, max_seq_length, regression=False):
        """
        df: 必须包含 'labels' 列，和 text_cols 中指定的列
        text_cols: ['text'] 或 ['text_a', 'text_b']
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.text_cols = text_cols
        self.max_seq_length = max_seq_length
        self.regression = regression

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        if len(self.text_cols) == 1:
            text = str(row[self.text_cols[0]])
            encoding = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_seq_length,
                padding="max_length",
            )
        elif len(self.text_cols) == 2:
            text_a = str(row[self.text_cols[0]])
            text_b = str(row[self.text_cols[1]])
            encoding = self.tokenizer(
                text_a,
                text_b,
                truncation=True,
                max_length=self.max_seq_length,
                padding="max_length",
            )
        else:
            raise ValueError("You can have up to 2 texts to classify!")

        item = {k: torch.tensor(v, dtype=torch.long) for k, v in encoding.items()}

        label = row["labels"]
        if self.regression:
            item["labels"] = torch.tensor(label, dtype=torch.float)
        else:
            item["labels"] = torch.tensor(label, dtype=torch.long)

        return item


# ======== 训练和评估循环 ========

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    device,
    regression=False,
    gradient_accumulation_steps=1,
):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc="Training", leave=False)):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss

        loss = loss / gradient_accumulation_steps
        loss.backward()

        if (step + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * gradient_accumulation_steps

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device, regression=False):
    model.eval()
    all_labels = []
    all_preds = []
    all_logits = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]
            outputs = model(**batch)
            logits = outputs.logits

            if regression:
                preds = logits.squeeze(-1).detach().cpu().numpy()
                labels_np = labels.detach().cpu().numpy()
            else:
                probs = F.softmax(logits, dim=-1)
                preds = torch.argmax(probs, dim=-1).detach().cpu().numpy()
                labels_np = labels.detach().cpu().numpy()

            all_labels.extend(labels_np.tolist())
            all_preds.extend(preds.tolist())
            all_logits.extend(logits.detach().cpu().numpy().tolist())

    if regression:
        # 回归任务：返回 pearson / spearman
        p = pearson_corr(all_preds, all_labels)
        s = spearman_corr(all_preds, all_labels)
        metrics = {"pearson": p, "spearman": s}
    else:
        acc = accuracy(all_preds, all_labels)
        pre = precision(all_preds, all_labels)
        rec = recall(all_preds, all_labels)
        f1_s = f1(all_preds, all_labels)
        metrics = {
            "accuracy": acc,
            "precision": pre,
            "recall": rec,
            "f1": f1_s,
        }

    return metrics, all_preds, all_logits


# ======== 高层 train / predict 接口，尽量保持你原来的用法 ========

def train(
    colname,
    train_df,
    eval_df,
    text_cols,
    output_dir,
    model="roberta-base",
    num_labels=2,
    num_train_epochs=10,
    train_batch_size=8,
    gradient_accumulation_steps=2,
    max_seq_length=512,
    cross_validate=False,
    balance_labels=True,
):
    print("Train size: %d" % len(train_df))
    print("Eval size: %d" % len(eval_df))
    print(train_df.head())
    print(eval_df.head())
    print("Is CUDA available? " + str(torch.cuda.is_available()))

    regression = num_labels == 1

    # label 平衡（过采样）
    if balance_labels and not regression:
        most_common = train_df["labels"].value_counts().idxmax()
        print("Most common label is: %s" % most_common)
        most_common_df = train_df[train_df["labels"] == most_common]
        concat_list = [most_common_df]
        for label, group in train_df[train_df["labels"] != most_common].groupby(
            "labels"
        ):
            concat_list.append(group.sample(replace=True, n=len(most_common_df)))
        train_df = pd.concat(concat_list)
        print("Train size after balancing: %d" % len(train_df))
        print(train_df["labels"].value_counts())

    # 打乱训练数据
    train_df = train_df.sample(frac=1).reset_index(drop=True)

    # 输出目录
    save_dir = os.path.join(output_dir, f"{colname}_train_size={len(train_df)}")
    os.makedirs(save_dir, exist_ok=True)
    best_model_dir = os.path.join(save_dir, "best_model")
    os.makedirs(best_model_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # tokenizer 和 model
    tokenizer, resolved_tok_path = _load_tokenizer(model)
    model_obj, resolved_mdl_path = _load_model_for_seqcls(model, num_labels=num_labels)
    model_obj.to(device)

    # Dataset / DataLoader
    max_len_per_text = int(max_seq_length / len(text_cols))

    train_dataset = TextClassificationDataset(
        train_df,
        tokenizer,
        text_cols=text_cols if len(text_cols) > 1 else ["text"],
        max_seq_length=max_len_per_text,
        regression=regression,
    )

    eval_dataset = TextClassificationDataset(
        eval_df,
        tokenizer,
        text_cols=text_cols if len(text_cols) > 1 else ["text"],
        max_seq_length=max_len_per_text,
        regression=regression,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=train_batch_size,
        shuffle=False,
    )

    # optimizer & scheduler
    t_total = len(train_loader) * num_train_epochs // gradient_accumulation_steps
    optimizer = AdamW(model_obj.parameters(), lr=2e-5)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * t_total),
        num_training_steps=t_total,
    )

    best_metric = None
    best_state_dict = None

    for epoch in range(num_train_epochs):
        print(f"Epoch {epoch + 1}/{num_train_epochs}")
        train_loss = train_one_epoch(
            model_obj,
            train_loader,
            optimizer,
            scheduler,
            device,
            regression=regression,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        print(f"Train loss: {train_loss:.4f}")

        metrics, _, _ = evaluate(model_obj, eval_loader, device, regression=regression)
        print("Eval metrics:", metrics)

        # 简单地用 f1 或 pearson 作 early saving 标准
        if regression:
            cur_metric = metrics["pearson"]
        else:
            cur_metric = metrics["f1"]

        if (best_metric is None) or (cur_metric > best_metric):
            best_metric = cur_metric
            best_state_dict = {k: v.cpu() for k, v in model_obj.state_dict().items()}
            if not cross_validate:
                # 非 CV 模式下，保存最好模型
                model_obj.save_pretrained(best_model_dir)
                tokenizer.save_pretrained(best_model_dir)
                print(f"Best model saved to {best_model_dir}")

    # 返回当前 model 对象和 tokenizer
    if best_state_dict is not None:
        model_obj.load_state_dict(best_state_dict)

    return model_obj, tokenizer, save_dir


def predict(
    fname,
    model_path,
    model=None,
    tokenizer=None,
    model_type="roberta-base",
    predict_list=None,
    index_list=None,
    index_colname="index",
    max_seq_length=512,
):
    print(model_path)

    if model is None or tokenizer is None:
        # 这里优先使用本地 model_path（一般是训练保存的 best_model）
        # 如果 model_path 不可用且 model_type 是 roberta-base，则会自动回退到 CUSTOM_MODEL_PATH 或再尝试下载
        if os.path.isdir(model_path) and (_find_valid_roberta_dir(model_path)):
            resolved = _find_valid_roberta_dir(model_path)
        else:
            resolved = _resolve_model_to_local_path(model_type)

        tokenizer = AutoTokenizer.from_pretrained(resolved, use_fast=True, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(resolved, local_files_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # 单文本 / 文本对自动判断
    if len(predict_list) == 0:
        raise ValueError("predict_list is empty")

    first_item = predict_list[0]
    is_pair = isinstance(first_item, (list, tuple)) and len(first_item) == 2

    preds = []
    batch_size = 32

    with torch.no_grad():
        for i in range(0, len(predict_list), batch_size):
            batch_items = predict_list[i : i + batch_size]
            if is_pair:
                texts_a = [str(x[0]) for x in batch_items]
                texts_b = [str(x[1]) for x in batch_items]
                enc = tokenizer(
                    texts_a,
                    texts_b,
                    truncation=True,
                    padding=True,
                    max_length=max_seq_length,
                    return_tensors="pt",
                )
            else:
                texts = [str(x) for x in batch_items]
                enc = tokenizer(
                    texts,
                    truncation=True,
                    padding=True,
                    max_length=max_seq_length,
                    return_tensors="pt",
                )

            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)
            batch_preds = torch.argmax(probs, dim=-1).detach().cpu().numpy().tolist()
            preds.extend(batch_preds)

    os.makedirs(model_path, exist_ok=True)
    out_path = os.path.join(model_path, f"{fname}_preds.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{index_colname}\tpred\n")
        for index, pred in zip(index_list, preds):
            f.write(f"{index}\t{pred}\n")

    print(f"Predictions saved to {out_path}")


# ======== 主程序入口 ========

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="If true, train model.",
    )
    parser.add_argument(
        "--train_data",
        type=str,
        default="../data/paired_annotations.csv",
        help="Input csv file.",
    )
    parser.add_argument(
        "--dev_split_size",
        type=float,
        default=0,
        help="Percentage of data to hold out for validation.",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=5,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--text_cols",
        type=str,
        help="Text columns, comma separated.",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        help="Column to evaluate.",
    )
    parser.add_argument(
        "--balance_labels",
        action="store_true",
        help="If true, balance label distributions via equal sampling.",
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="If true, run cross validation.",
    )

    parser.add_argument(
        "--predict",
        action="store_true",
        help="If true, predict.",
    )
    parser.add_argument(
        "--predict_data",
        type=str,
        default="../data/paired_utterances.csv",
        help="Input csv file.",
    )
    parser.add_argument(
        "--predict_index_col",
        type=str,
        help="Index column for mapping predictions to input.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="roberta-base",
        help="Model type (huggingface model name).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/roberta",
        help="Output directory.",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    transformers_logger = logging.getLogger("transformers")
    transformers_logger.setLevel(logging.WARNING)

    # 读训练数据
    print("Loading data from %s" % args.train_data)
    train_data = pd.read_csv(args.train_data).sample(frac=1)
    train_data = train_data[~train_data[args.label_col].isnull()]
    print("Loaded %d training examples." % len(train_data))

    model_type = args.model_type
    text_cols = args.text_cols.split(",")
    print("Text columns:", text_cols)
    output_dir = args.output_dir

    model = None
    tokenizer = None
    last_save_dir = None

    if args.cv or args.train:
        print("Using %s as label" % args.label_col)
        if len(text_cols) == 1:
            train_data = train_data.rename(
                columns={text_cols[0]: "text", args.label_col: "labels"}
            )
            if args.train:
                cols = ["text", "labels"]
            else:
                cols = [args.predict_index_col, "text", "labels"]
            text_cols_used = ["text"]
        elif len(text_cols) == 2:
            train_data = train_data.rename(
                columns={
                    text_cols[0]: "text_a",
                    text_cols[1]: "text_b",
                    args.label_col: "labels",
                }
            )
            if args.train:
                cols = ["text_a", "text_b", "labels"]
            else:
                cols = [args.predict_index_col, "text_a", "text_b", "labels"]
            text_cols_used = ["text_a", "text_b"]
        else:
            print("You can have up to 2 texts to classify!")
            exit()
        train_data = train_data[cols].dropna()

    # 普通训练
    if args.train:
        if args.dev_split_size > 0:
            train_df, eval_df = train_test_split(
                train_data,
                test_size=args.dev_split_size,
                random_state=42,
            )
        else:
            train_df = train_data
            eval_df = train_data

        model, tokenizer, last_save_dir = train(
            args.label_col,
            train_df,
            eval_df,
            text_cols_used,
            output_dir,
            model_type,
            num_train_epochs=args.num_train_epochs,
            balance_labels=args.balance_labels,
        )

    # 交叉验证
    if args.cv:
        n = 5
        kf = KFold(n_splits=n, random_state=42, shuffle=True)
        k = 0

        for train_index, val_index in kf.split(train_data):
            print("Split %d" % k)
            output_dir_k = os.path.join(output_dir, f"{args.label_col}_k{k}")
            train_df = train_data.iloc[train_index]
            eval_df = train_data.iloc[val_index]

            model, tokenizer, save_dir_k = train(
                args.label_col,
                train_df,
                eval_df,
                text_cols_used,
                output_dir=output_dir_k,
                model=model_type,
                num_train_epochs=args.num_train_epochs,
                balance_labels=args.balance_labels,
                cross_validate=True,
            )

            if len(text_cols_used) == 1:
                predict_list = eval_df["text"].tolist()
            elif len(text_cols_used) == 2:
                predict_list = eval_df[["text_a", "text_b"]].values.tolist()
            else:
                print("You can have up to 2 texts to classify!")
                exit()

            index_list = eval_df[args.predict_index_col].tolist()
            fname = (
                f"{args.label_col}_"
                f"{args.train_data.split('/')[-1].split('.')[0]}_split_{k}"
            )

            predict(
                fname,
                save_dir_k,
                model,
                tokenizer,
                model_type,
                predict_list=predict_list,
                index_list=index_list,
                index_colname=args.predict_index_col,
            )

            k += 1

        # CV 结束后，再在全量数据上训一个最终模型
        if args.dev_split_size > 0:
            train_df, eval_df = train_test_split(
                train_data, test_size=args.dev_split_size, random_state=42
            )
        else:
            train_df = train_data
            eval_df = train_data

        model, tokenizer, last_save_dir = train(
            args.label_col,
            train_df,
            eval_df,
            text_cols_used,
            output_dir,
            model_type,
            num_train_epochs=args.num_train_epochs,
            balance_labels=args.balance_labels,
        )

    # 预测
    if args.predict:
        if last_save_dir is None:
            # 若没有刚刚训练好的模型，则默认使用 output_dir 下的 best_model
            last_save_dir = os.path.join(output_dir, "best_model")
        print("Loading data for prediction from %s" % args.predict_data)
        predict_data = pd.read_csv(args.predict_data)

        if len(text_cols) == 1:
            predict_df = predict_data.rename(columns={text_cols[0]: "text"})[
                [args.predict_index_col, "text"]
            ].dropna()
            predict_list = predict_df["text"].tolist()
        elif len(text_cols) == 2:
            predict_df = predict_data.rename(
                columns={text_cols[0]: "text_a", text_cols[1]: "text_b"}
            )[[args.predict_index_col, "text_a", "text_b"]].dropna()
            predict_list = predict_df[["text_a", "text_b"]].values.tolist()
        else:
            print("You can have up to 2 texts to classify!")
            exit()

        index_list = predict_df[args.predict_index_col].tolist()
        fname = (
            f"{args.label_col}_"
            f"{args.predict_data.split('/')[-1].split('.')[0]}"
        )

        predict(
            fname,
            last_save_dir,
            model,
            tokenizer,
            model_type,
            predict_list=predict_list,
            index_list=index_list,
            index_colname=args.predict_index_col,
        )

