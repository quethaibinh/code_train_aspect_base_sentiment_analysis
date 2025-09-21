import os
os.environ["WANDB_DISABLED"] = "true"
import re
import json
import time
import argparse
import logging
from typing import List, Dict, Any

import requests
import pandas as pd
from tqdm import tqdm

# Hugging Face
from datasets import Dataset, DatasetDict
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)
import torch

# DB
from sqlalchemy import create_engine, Table, Column, Integer, String, Text, MetaData, JSON

# --------------------------- CONFIG ---------------------------
TIKI_LISTING_API = "https://tiki.vn/api/personalish/v1/blocks/listings"
TIKI_REVIEW_API = "https://tiki.vn/api/v2/reviews"

# Pre-trained models (tune if you prefer other checkpoints)
OVERALL_MODEL = "FPTAI/vibert-base-cased"  # dùng để fine-tune overall sentiment
ASPECT_MODEL = "FPTAI/vibert-base-cased"   # dùng để fine-tune aspect sentiment

# Nếu bạn muốn dùng 1 model sẵn có cho weak-label sentiment (ViBERT)
WEAK_SENT_MODEL = "FPTAI/vibert-base-cased"

# Aspects & keyword heuristics cho sách
ASPECT_KEYWORDS = {
    "noi_dung": [
        "nội dung", "ý nghĩa", "câu chuyện", "kiến thức", "bài học", "chủ đề", "tác giả", "dịch", "dich" "dịch thuật", "phong cách viết",
        "chiêm nghiệm", "bản dịch", "thông điệp", "tâm lý học", "giá trị", "bổ ích", "hấp dẫn", "ok", "oke", "dễ hiểu", "khó hiểu",
        "sâu sắc", "truyền tải", "chi tiết", "lời văn", "cảm nhận", "đáng đọc", "hay", "chán", "nhàm chán", "lỗi chính tả", "sai chính tả"
    ],
    "hinh_thuc": [
        "bìa", "giấy", "in ấn", "chất lượng giấy", "trang sách", "hình ảnh", "minh họa", "mực in", "đóng gói", "bọc sách", "xinh", "xinhh", "thơm"
        "bẩn", "rách", "xước", "móp", "cũ", "mới", "đẹp", "dày", "mỏng", "seal", "ố", "bụi", "sạch", "bong keo", "gấp góc", "bìa cứng", "bìa mềm"
    ],
    "gia_ca": [
        "giá", "giá cả", "giá tiền", "đắt", "rẻ", "khuyến mãi", "sale", "giá tốt", "đáng tiền", "đắt đỏ", "giảm giá", "niêm yết"
    ],
    "giao_hang": [
        "giao hàng", "ship", "vận chuyển", "đóng gói", "nhận hàng", "thời gian giao", "chuyển phát", "freeship", "shop", "tiki", "hoa toc", "hỏa tốc"
    ],
    "dich_vu": [
        "đổi trả", "hỗ trợ", "dịch vụ", "chăm sóc khách hàng", "tư vấn", "phản hồi", "hoàn tiền", "nhan", "nhắn"
    ]
}
# --------------------------- DATA LOADING FOR BOOK REVIEWS ---------------------------
def load_book_reviews_csv(csv_path: str) -> pd.DataFrame:
    """Đọc file tiki_reviews_content.csv và chuẩn hóa cột."""
    df = pd.read_csv(csv_path, sep='|')
    # Đổi tên cột cho thống nhất
    df = df.rename(columns={"content": "text", "rating": "rating", "product_id": "product_id", "product_name": "product_name"})
    # Loại bỏ các dòng không có review
    df = df.dropna(subset=["text"])
    return df

# Ánh xạ rating sang label sentiment
def rating_to_label(rating: int) -> str:
    if rating <= 2:
        return "NEGATIVE"
    elif rating == 3:
        return "NEUTRAL"
    else:
        return "POSITIVE"

# Tạo aspect_pairs cho từng review
def make_aspect_pairs_for_book(text: str, overall_label: str) -> list:
    aspects = detect_aspects(text)
    return [(asp, overall_label) for asp in aspects]

# DB URL (Postgres) - set via env var or fallback to sqlite for demo
DATABASE_URL = "postgresql+psycopg2://postgres:thanh2004@localhost:5432/absa_db"

# Tokenizer/model cache dir (optional)
HF_CACHE = os.getenv("HF_HOME", None)

# --------------------------- LOGGING ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------- UTIL: Tiki API ---------------------------


# --------------------------- PREPROCESS ---------------------------
RE_HTML = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"http\S+")


def clean_text(text: str) -> str:
    if not text:
        return ""
    s = text
    s = RE_HTML.sub(" ", s)
    s = RE_URL.sub(" ", s)
    s = s.replace("\n", " ")
    s = s.strip()
    # normalize whitespace
    s = re.sub(r"\s+", " ", s)
    return s

# --------------------------- ASPECT DETECTION (keywords) ---------------------------

def detect_aspects(text: str, keywords: Dict[str, List[str]] = ASPECT_KEYWORDS) -> List[str]:
    """Trả về danh sách aspect được detect theo keyword matching (weak heuristic)."""
    text_lower = text.lower()
    found = []
    for aspect, kw_list in keywords.items():
        for kw in kw_list:
            if kw.lower() in text_lower:
                found.append(aspect)
                break
    return found

# --------------------------- WEAK LABEL via HF sentiment pipeline ---------------------------

def get_weak_sentiment_pipeline(device: int = 0):
    """Tạo pipeline sentiment multilingual để gán nhãn weak cho dữ liệu chưa label.
    Lưu ý: model sẽ được tải từ hub lần đầu, cần internet.
    """
    # cho trường hợp không có GPU
    if torch.cuda.is_available() and device is not None:
        dev = 0
    else:
        dev = -1
    pipe = pipeline("sentiment-analysis", model=WEAK_SENT_MODEL, tokenizer=WEAK_SENT_MODEL, device=dev)
    return pipe


def weak_label_sentiment(text: str, pipe) -> str:
    """Trả về one of ['NEGATIVE','NEUTRAL','POSITIVE'] hoặc tương ứng checkpoint trả về.
    Nếu model trả về labels khác, bạn nên map lại.
    """
    try:
        out = pipe(text[:512])  # cắt ngắn
        if isinstance(out, list) and len(out) > 0:
            label = out[0].get("label")
            return label
    except Exception as e:
        logger.warning(f"weak_label_sentiment failed: {e}")
    return "NEUTRAL"

# --------------------------- DATA COLLECTION & BUILD DATAFRAME ---------------------------



# --------------------------- MAKE WEAK LABELED DATASET ---------------------------

def make_weak_labeled_dataset(reviews: List[Dict[str, Any]], pipe) -> pd.DataFrame:
    """Tạo DataFrame với các cột: text, overall_label_weak, aspects(list), aspect_pairs (list of tuples (aspect, weak_label))"""
    records = []
    for r in tqdm(reviews, desc="weak-labeling"):
        text = r["text"]
        overall_label = weak_label_sentiment(text, pipe)
        aspects = detect_aspects(text)
        aspect_pairs = []
        for asp in aspects:
            # có thể gắn nhãn sentiment cho câu liên quan đến aspect bằng cách cắt câu chứa keyword
            # Ở đây dùng weak-label trên toàn review như proxy
            asp_label = overall_label
            aspect_pairs.append((asp, asp_label))
        records.append({
            "product_id": r["product_id"],
            "spid": r["spid"],
            "review_id": r["review_id"],
            "text": text,
            "overall_label_weak": overall_label,
            "aspects": aspects,
            "aspect_pairs": aspect_pairs,
        })
    df = pd.DataFrame(records)
    return df

# --------------------------- PREPARE HF DATASETS ---------------------------

def prepare_overall_dataset_from_df(df: pd.DataFrame, label_map: Dict[str, int] = None) -> Dataset:
    """map overall_label_weak e.g. 'POSITIVE'->2, 'NEUTRAL'->1, 'NEGATIVE'->0"""
    if label_map is None:
        label_map = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
    # CHUẨN HÓA NHÃN VỀ IN HOA
    df["overall_label_weak"] = df["overall_label_weak"].str.upper()
    df2 = df[["text", "overall_label_weak"]].dropna()
    df2 = df2[df2["overall_label_weak"].isin(label_map.keys())]
    df2 = df2.rename(columns={"overall_label_weak": "label", "text": "text"})
    df2["label"] = df2["label"].map(label_map)
    ds = Dataset.from_pandas(df2)
    return ds


def prepare_aspect_dataset_from_df(df: pd.DataFrame, label_map: Dict[str, int] = None) -> Dataset:
    """Tạo dataset dạng: input_text = review + SEP + aspect_name, label in {0,1,2}
    Dùng khi bạn đã có aspect_pairs weak labels (aspect, labelStr)
    """
    if label_map is None:
        label_map = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
    rows = []
    for _, r in df.iterrows():
        aspect_pairs = r.get("aspect_pairs", [])
        # Nếu aspect_pairs là string, eval về list
        if isinstance(aspect_pairs, str):
            try:
                aspect_pairs = eval(aspect_pairs)
            except Exception:
                continue
        for pair in aspect_pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            asp, asp_label = pair
            if isinstance(asp_label, str):
                asp_label = asp_label.upper()  # CHUẨN HÓA NHÃN VỀ IN HOA
            else:
                continue
            if asp_label not in label_map:
                continue
            in_text = f"{r['text']} [SEP] {asp}"
            rows.append({"text": in_text, "label": label_map[asp_label]})
    if not rows:
        raise ValueError("Không có sample hợp lệ trong aspect_pairs! Hãy kiểm tra lại nhãn aspect trong dữ liệu (nên là POSITIVE, NEGATIVE, NEUTRAL hoặc viết thường cũng được).")
    dfa = pd.DataFrame(rows)
    ds = Dataset.from_pandas(dfa)
    return ds

# --------------------------- TOKENIZE & TRAIN HELPERS ---------------------------

# Tạo tokenizer toàn cục (dùng cho tokenize_function bên dưới)
global_tokenizer = AutoTokenizer.from_pretrained("FPTAI/vibert-base-cased")

def tokenize(batch):
    return global_tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=256
    )

def tokenize_function(tokenizer, examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=256)


def compute_metrics(pred):
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")
    logits, labels = pred
    preds = logits.argmax(-1)
    acc = metric_acc.compute(predictions=preds, references=labels)
    f1 = metric_f1.compute(predictions=preds, references=labels, average="macro")
    return {"accuracy": acc["accuracy"], "f1_macro": f1["f1"]}

# --------------------------- TRAINER WRAPPERS ---------------------------

def train_sequence_classifier(ds, model_name, output_dir, num_labels, epochs):
    # Nếu ds chưa có train/validation/test thì chia lại
    if "train" not in ds or "validation" not in ds or "test" not in ds:
        ds = ds["train"].train_test_split(test_size=0.2, seed=42)
        ds = DatasetDict({
            "train": ds["train"],
            "validation": ds["test"].train_test_split(test_size=0.5, seed=42)["train"],
            "test": ds["test"].train_test_split(test_size=0.5, seed=42)["test"],
        })

    # Tokenize
    tokenized = ds.map(tokenize, batched=True)

    # Training args
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",                  # tắt hẳn wandb
        dataloader_num_workers=2           # giảm worker cho Colab
    )

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    # Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=lambda p: compute_metrics((p.predictions, p.label_ids)) if p.label_ids is not None else {},
    )

    # Train
    trainer.train()

    # Evaluate trên tập test
    metrics = trainer.evaluate(eval_dataset=tokenized["test"])
    logger.info(f"Test metrics: {metrics}")
    print("Test metrics:", metrics)

    # Lưu kết quả test ra file JSON
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "test_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)

    print(f"Test results đã được lưu tại: {results_path}")

    return output_dir
# --------------------------- INFERENCE & SAVE TO DB ---------------------------


# --------------------------- MAIN (CLI) ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--product-urlkey", type=str, default="dien-thoai-smartphone")
    parser.add_argument("--pages", type=int, default=1)
    parser.add_argument("--make-weak-dataset", action="store_true")
    parser.add_argument("--train-overall", action="store_true")
    parser.add_argument("--train-aspect", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--product-id", type=int)
    parser.add_argument("--spid", type=int)
    parser.add_argument("--auto-label", action="store_true", help="Gán nhãn tự động bằng mô hình WEAK_SENT_MODEL thay vì rating")
    args = parser.parse_args()

    if args.make_weak_dataset:
        # Đọc dữ liệu review sách từ file csv
        csv_path = "tiki_reviews_content.csv"
        if not os.path.exists(csv_path):
            raise RuntimeError("Không tìm thấy file tiki_reviews_content.csv")
        df = load_book_reviews_csv(csv_path)
        # Nếu có --auto-label thì dùng mô hình để gán nhãn tự động
        if hasattr(args, 'auto_label') and args.auto_label:
            print("Gán nhãn tự động bằng mô hình WEAK_SENT_MODEL...")
            pipe = get_weak_sentiment_pipeline()
            from tqdm import tqdm
            labels = []
            for text in tqdm(df["text"], desc="Auto-labeling"):
                label = weak_label_sentiment(str(text), pipe)
                labels.append(label)
            df["overall_label_weak"] = labels
        else:
            # Gán nhãn overall sentiment từ rating
            df["overall_label_weak"] = df["rating"].apply(rating_to_label)
        # Tạo aspects và aspect_pairs
        df["aspects"] = df["text"].apply(lambda x: detect_aspects(str(x)))
        df["aspect_pairs"] = df.apply(lambda row: make_aspect_pairs_for_book(str(row["text"]), row["overall_label_weak"]), axis=1)
        df.to_csv("weak_reviews.csv", index=False)
        logger.info(f"Saved weak-labeled book reviews -> weak_reviews.csv")

    if args.train_overall:
        # Đọc train/val/test đã được tách sẵn
        if not (os.path.exists("train.csv") and os.path.exists("val.csv") and os.path.exists("test.csv")):
            raise RuntimeError("Không tìm thấy train.csv, val.csv, test.csv. Hãy chạy split_data.py trước!")
        df_train = pd.read_csv("train.csv")
        df_val = pd.read_csv("val.csv")
        df_test = pd.read_csv("test.csv")
        ds_train = prepare_overall_dataset_from_df(df_train)
        ds_val = prepare_overall_dataset_from_df(df_val)
        ds_test = prepare_overall_dataset_from_df(df_test)
        dataset = DatasetDict({
            "train": ds_train,
            "validation": ds_val,
            "test": ds_test
        })
        outdir = train_sequence_classifier(
            dataset, 
            OVERALL_MODEL, 
            output_dir="model_overall", 
            num_labels=3, 
            epochs=10
        )
        logger.info(f"Trained overall model saved to {outdir}")

    if args.train_aspect:
        # Đọc train/val/test đã được tách sẵn
        if not (os.path.exists("train.csv") and os.path.exists("val.csv") and os.path.exists("test.csv")):
            raise RuntimeError("Không tìm thấy train.csv, val.csv, test.csv. Hãy chạy split_data.py trước!")
        df_train = pd.read_csv("train.csv")
        df_val = pd.read_csv("val.csv")
        df_test = pd.read_csv("test.csv")
        # Xử lý aspect_pairs cho từng file
        for df in [df_train, df_val, df_test]:
            if "aspect_pairs" in df.columns:
                try:
                    df["aspect_pairs"] = df["aspect_pairs"].apply(lambda x: eval(x) if isinstance(x, str) else x)
                except Exception:
                    pass
        ds_train = prepare_aspect_dataset_from_df(df_train)
        ds_val = prepare_aspect_dataset_from_df(df_val)
        ds_test = prepare_aspect_dataset_from_df(df_test)
        dataset = DatasetDict({
            "train": ds_train,
            "validation": ds_val,
            "test": ds_test
        })
        outdir = train_sequence_classifier(
            dataset,
            ASPECT_MODEL,
            output_dir="model_aspect",
            num_labels=3,
            epochs=10
        )
        logger.info(f"Trained aspect model saved to {outdir}")

if __name__ == "__main__":
    main()
