from datasets import load_dataset
from clearml import Dataset

def get_data() -> None:
    train_subset = load_dataset("MonoHime/ru_sentiment_dataset", split="train")
    test_subset = load_dataset("MonoHime/ru_sentiment_dataset", split="validation")

    train_subset.to_pandas().to_csv("../data/train.csv", index=False, encoding='utf-8')
    test_subset.to_pandas().to_csv("../data/test.csv", index=False, encoding='utf-8')


def make_dataset(path: str) -> None:
    dataset = Dataset.create(
        dataset_name="RuSentiment",
        dataset_project="MLOpsPrac",
        dataset_version="1.0"
    )

    dataset.add_files(path=path)
    dataset.upload()
    dataset.finalize()


if __name__ == "__main__":
    get_data()
    make_dataset("../data")
