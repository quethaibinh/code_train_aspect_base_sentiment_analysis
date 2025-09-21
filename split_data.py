import pandas as pd
from datasets import Dataset
from datasets import DatasetDict

def split_and_save(csv_path, seed=42):
    df = pd.read_csv(csv_path)
    ds = Dataset.from_pandas(df)
    # Chia 70% train, 15% val, 15% test
    ds_split = ds.train_test_split(test_size=0.3, seed=seed)
    temp_split = ds_split["test"].train_test_split(test_size=0.5, seed=seed)
    dataset = DatasetDict({
        "train": ds_split["train"],
        "validation": temp_split["train"],
        "test": temp_split["test"]
    })
    # Lưu ra file
    dataset['train'].to_pandas().to_csv('train.csv', index=False)
    dataset['validation'].to_pandas().to_csv('val.csv', index=False)
    dataset['test'].to_pandas().to_csv('test.csv', index=False)
    print("Đã lưu train.csv, val.csv, test.csv")

if __name__ == "__main__":
    split_and_save('weak_reviews.csv')
