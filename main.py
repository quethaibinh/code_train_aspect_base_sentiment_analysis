# Đánh giá lại mô hình trên tập test
import os
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

def load_test_set(csv_path, label_col, text_col, label_map):
	df = pd.read_csv(csv_path)
	df = df[[text_col, label_col]].dropna()
	# Chuẩn hóa nhãn về chữ thường và loại bỏ khoảng trắng
	df[label_col] = df[label_col].astype(str).str.strip().str.lower()
	df = df[df[label_col].isin(label_map.keys())]
	df['label'] = df[label_col].map(label_map)
	print(f"Số lượng mẫu hợp lệ để đánh giá overall: {len(df)}")
	return df[text_col].tolist(), df['label'].tolist()

def evaluate_model(model_dir, texts, true_labels):
	tokenizer = AutoTokenizer.from_pretrained(model_dir)
	model = AutoModelForSequenceClassification.from_pretrained(model_dir)
	model.eval()
	preds = []
	with torch.no_grad():
		for text in texts:
			inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256)
			outputs = model(**inputs)
			pred = torch.argmax(outputs.logits, dim=1).item()
			preds.append(pred)
	acc = accuracy_score(true_labels, preds)
	f1 = f1_score(true_labels, preds, average="weighted")
	prec = precision_score(true_labels, preds, average="weighted", zero_division=0)
	rec  = recall_score(true_labels, preds, average="weighted", zero_division=0)
	return acc, prec, rec, f1

if __name__ == "__main__":
	# Đường dẫn model và file test
	overall_model_dir = "model_overall_1/checkpoint-13205"  # đổi checkpoint nếu cần
	aspect_model_dir = "model_aspect_1/checkpoint-9708"    # đổi checkpoint nếu cần
	test_csv = "test.csv"  # hoặc file test riêng nếu có

	# Đánh giá model overall
	label_map = {"positive": 2, "neutral": 1, "negative": 0}
	texts, labels = load_test_set(test_csv, label_col="overall_label_weak", text_col="text", label_map=label_map)
	acc, prec, rec, f1 = evaluate_model(overall_model_dir, texts, labels)
	print(f"[Overall] Accuracy: {acc:.4f}, Precisiono: {prec:.4f}, Recall: {rec:.4f} F1-macro: {f1:.4f}")

	# Đánh giá model aspect (nếu có aspect_pairs)
	df = pd.read_csv(test_csv)
	if "aspect_pairs" in df.columns:
		try:
			# Chuyển chuỗi aspect_pairs thành list nếu cần
			df["aspect_pairs"] = df["aspect_pairs"].apply(lambda x: eval(x) if isinstance(x, str) else x)
		except Exception:
			pass
		aspect_texts = []
		aspect_labels = []
		for _, row in df.iterrows():
			aspect_pairs = row.get("aspect_pairs", [])
			if not isinstance(aspect_pairs, (list, tuple)):
				continue
			for pair in aspect_pairs:
				if isinstance(pair, (list, tuple)) and len(pair) == 2:
					asp, asp_label = pair
					# Chuẩn hóa nhãn aspect về chữ thường và loại bỏ khoảng trắng
					asp_label_norm = str(asp_label).strip().lower()
					if asp_label_norm not in label_map:
						continue
					in_text = f"{row['text']} [SEP] {asp}"
					aspect_texts.append(in_text)
					aspect_labels.append(label_map[asp_label_norm])
				else:
					# Cảnh báo nếu gặp tuple không hợp lệ
					print(f"[Cảnh báo] aspect_pair không hợp lệ: {pair}")
		print(f"Số lượng mẫu hợp lệ để đánh giá aspect: {len(aspect_texts)}")
		if aspect_texts:
			acc_a, prec_a, rec_a, f1_a = evaluate_model(aspect_model_dir, aspect_texts, aspect_labels)
			print(f"[Aspect] Accuracy: {acc_a:.4f}, Precision: {prec_a:.4f}, Recall: {rec_a:.4f}, F1-macro: {f1_a:.4f}")
		else:
			print("Không có dữ liệu aspect để đánh giá.")
