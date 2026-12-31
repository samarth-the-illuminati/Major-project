import json
from pathlib import Path

from datasets import load_dataset


TRAINING_OUTPUT = Path("data/training/long_doc_train_subset.json")
EVALUATION_FILE = Path("data/evaluation/long_doc_test_dataset.json")

# GovReport: long government report documents (often several thousand
# words) paired with human-written summaries. This is a genuinely
# long-document dataset, unlike XSum's short news articles.
#
# If GovReport is unavailable or too slow to download in your
# environment, set DATASET_NAME to "cnn_dailymail" and
# DATASET_CONFIG to "3.0.0" as a more moderate-length fallback
# (documents average ~800 words vs XSum's ~400).
DATASET_NAME = "ccdv/govreport-summarization"
DATASET_CONFIG = None
TRAIN_SPLIT = "train"

NUMBER_OF_TRAINING_EXAMPLES = 150
SEED = 123


def load_evaluation_ids() -> set:
    if not EVALUATION_FILE.exists():
        return set()

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        evaluation_data = json.load(file)

    return {str(item["id"]) for item in evaluation_data}


def main():
    TRAINING_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    evaluation_ids = load_evaluation_ids()

    print(f"Loading dataset: {DATASET_NAME}")
    print(f"Split: {TRAIN_SPLIT}")
    print(f"Requested training examples: {NUMBER_OF_TRAINING_EXAMPLES}")
    print(f"Evaluation IDs excluded: {len(evaluation_ids)}")

    if DATASET_CONFIG:
        dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=TRAIN_SPLIT)
    else:
        dataset = load_dataset(DATASET_NAME, split=TRAIN_SPLIT)

    dataset = dataset.shuffle(seed=SEED)

    # GovReport field names: "report", "summary"
    # CNN/DailyMail field names: "article", "highlights"
    document_field = "report" if "report" in dataset.column_names else "article"
    summary_field = "summary" if "summary" in dataset.column_names else "highlights"

    training_examples = []

    for index, item in enumerate(dataset):
        document_id = str(index)

        document = item[document_field].strip()
        summary = item[summary_field].strip()

        if document_id in evaluation_ids:
            continue

        if not document or not summary:
            continue

        training_examples.append(
            {
                "id": document_id,
                "document": document,
                "summary": summary,
                "document_word_count": len(document.split()),
            }
        )

        if len(training_examples) >= NUMBER_OF_TRAINING_EXAMPLES:
            break

    with open(TRAINING_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(training_examples, file, ensure_ascii=False, indent=2)

    average_words = sum(
        e["document_word_count"] for e in training_examples
    ) / len(training_examples)

    print("\nTraining data saved successfully.")
    print(f"File: {TRAINING_OUTPUT}")
    print(f"Valid training examples: {len(training_examples)}")
    print(f"Average document length: {average_words:.0f} words")

    first = training_examples[0]
    print("\nFirst example preview:")
    print(f"ID: {first['id']}")
    print(f"Document word count: {first['document_word_count']}")
    print(f"Document: {first['document'][:300]}...")
    print(f"Reference summary: {first['summary'][:300]}...")


if __name__ == "__main__":
    main()
