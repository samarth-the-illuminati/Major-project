import json
from pathlib import Path

from datasets import load_dataset


OUTPUT_DIR = Path("data/evaluation")
OUTPUT_FILE = OUTPUT_DIR / "long_doc_test_dataset.json"

DATASET_NAME = "ccdv/govreport-summarization"
DATASET_CONFIG = None
SPLIT = "test"

NUMBER_OF_EXAMPLES = 30
SEED = 42


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset: {DATASET_NAME}")
    print(f"Split: {SPLIT}")
    print(f"Examples to save: {NUMBER_OF_EXAMPLES}")

    if DATASET_CONFIG:
        dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=SPLIT)
    else:
        dataset = load_dataset(DATASET_NAME, split=SPLIT)

    dataset = dataset.shuffle(seed=SEED)
    subset = dataset.select(range(min(NUMBER_OF_EXAMPLES, len(dataset))))

    document_field = "report" if "report" in dataset.column_names else "article"
    summary_field = "summary" if "summary" in dataset.column_names else "highlights"

    evaluation_examples = []

    for index, item in enumerate(subset):
        document = item[document_field].strip()
        summary = item[summary_field].strip()

        if not document or not summary:
            continue

        evaluation_examples.append(
            {
                "id": str(index),
                "document": document,
                "summary": summary,
                "document_word_count": len(document.split()),
            }
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(evaluation_examples, file, ensure_ascii=False, indent=2)

    average_words = sum(
        e["document_word_count"] for e in evaluation_examples
    ) / len(evaluation_examples)

    print("\nEvaluation data saved successfully.")
    print(f"File: {OUTPUT_FILE}")
    print(f"Valid examples: {len(evaluation_examples)}")
    print(f"Average document length: {average_words:.0f} words")

    first = evaluation_examples[0]
    print("\nFirst example preview:")
    print(f"ID: {first['id']}")
    print(f"Document word count: {first['document_word_count']}")
    print(f"Document: {first['document'][:300]}...")
    print(f"Reference summary: {first['summary'][:300]}...")


if __name__ == "__main__":
    main()
