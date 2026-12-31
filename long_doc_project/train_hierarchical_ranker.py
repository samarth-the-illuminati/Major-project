import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from contextual_gate_summarizer import create_candidate_units
from hierarchical_gate_summarizer import HierarchicalGateRanker


DATASET_PATH = Path("data/training/long_doc_train_subset.json")
MODEL_PATH = Path("models/hierarchical_ranker.pt")
HISTORY_PATH = Path("output/hierarchical_training_history.csv")

EMBEDDING_DIM = 384
HIDDEN_DIM = 128
CHUNK_SIZE = 25  # local gate never carries state across more than this many candidates

EPOCHS = 15
LEARNING_RATE = 0.001

TOP_POSITIVE_CANDIDATES = 5  # slightly higher than the short-doc project
                              # since long-document reference summaries
                              # are themselves longer
VALIDATION_RATIO = 0.20
RANDOM_SEED = 42

# Long documents can have hundreds of candidate units. Truncate the
# candidate sequence fed to the ranker during training/inference to
# keep CPU training tractable — this cap itself is part of what the
# long-document experiment should report and discuss.
MAX_CANDIDATES_PER_DOCUMENT = 200


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_top_k_weak_labels(
    document_candidates: List[str],
    reference_summary: str,
    encoder: SentenceTransformer,
) -> Tuple[np.ndarray, np.ndarray]:
    reference_candidates = create_candidate_units(reference_summary)

    document_embeddings = encoder.encode(
        document_candidates,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    if not reference_candidates:
        labels = np.zeros(len(document_candidates), dtype=np.float32)
        labels[0] = 1.0
        return labels, document_embeddings

    reference_embeddings = encoder.encode(
        reference_candidates,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    similarity_matrix = cosine_similarity(document_embeddings, reference_embeddings)
    maximum_similarities = similarity_matrix.max(axis=1)

    positive_count = min(TOP_POSITIVE_CANDIDATES, len(document_candidates))
    positive_indices = np.argsort(maximum_similarities)[-positive_count:]

    labels = np.zeros(len(document_candidates), dtype=np.float32)
    labels[positive_indices] = 1.0

    return labels, document_embeddings


def prepare_examples(dataset: List[Dict], encoder: SentenceTransformer) -> List[Dict]:
    examples = []
    truncated_count = 0

    for index, item in enumerate(dataset, start=1):
        document_candidates = create_candidate_units(item["document"])

        if len(document_candidates) > MAX_CANDIDATES_PER_DOCUMENT:
            document_candidates = document_candidates[:MAX_CANDIDATES_PER_DOCUMENT]
            truncated_count += 1

        if len(document_candidates) < 2:
            continue

        labels, embeddings = create_top_k_weak_labels(
            document_candidates=document_candidates,
            reference_summary=item["summary"],
            encoder=encoder,
        )

        examples.append(
            {
                "id": item["id"],
                "embeddings": embeddings,
                "labels": labels,
                "candidate_count": len(document_candidates),
                "positive_count": int(labels.sum()),
            }
        )

        if index % 10 == 0 or index == len(dataset):
            print(f"Prepared {index}/{len(dataset)} documents")

    print(
        f"\n{truncated_count}/{len(dataset)} documents were truncated to "
        f"{MAX_CANDIDATES_PER_DOCUMENT} candidate units for training."
    )

    return examples


def split_examples(examples: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    shuffled = examples.copy()
    random.shuffle(shuffled)

    validation_size = max(1, int(len(shuffled) * VALIDATION_RATIO))

    return shuffled[validation_size:], shuffled[:validation_size]


def calculate_positive_weight(examples: List[Dict]) -> torch.Tensor:
    positive_count = sum(e["labels"].sum() for e in examples)
    total_count = sum(len(e["labels"]) for e in examples)
    negative_count = total_count - positive_count

    if positive_count == 0:
        return torch.tensor(1.0)

    return torch.tensor(negative_count / positive_count, dtype=torch.float32)


def evaluate_model(
    model: HierarchicalGateRanker,
    examples: List[Dict],
    loss_function: nn.Module,
) -> float:
    model.eval()
    total_loss = 0.0

    with torch.inference_mode():
        for example in examples:
            embedding_tensor = torch.tensor(
                example["embeddings"], dtype=torch.float32
            ).unsqueeze(0)
            label_tensor = torch.tensor(
                example["labels"], dtype=torch.float32
            ).unsqueeze(0)

            raw_scores = model(embedding_tensor)
            loss = loss_function(raw_scores, label_tensor)
            total_loss += loss.item()

    return total_loss / len(examples)


def save_checkpoint(model: HierarchicalGateRanker, epoch: int, validation_loss: float) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "embedding_dim": EMBEDDING_DIM,
            "hidden_dim": HIDDEN_DIM,
            "epoch": epoch,
            "validation_loss": validation_loss,
            "top_positive_candidates": TOP_POSITIVE_CANDIDATES,
            "max_candidates_per_document": MAX_CANDIDATES_PER_DOCUMENT,
            "trained_on": "long_document_dataset",
            "chunk_size": CHUNK_SIZE,
            "architecture": "hierarchical_local_gate_global_attention",
        },
        MODEL_PATH,
    )


def train_model(
    training_examples: List[Dict],
    validation_examples: List[Dict],
) -> Tuple[HierarchicalGateRanker, List[Dict]]:
    model = HierarchicalGateRanker(input_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM, chunk_size=CHUNK_SIZE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    positive_weight = calculate_positive_weight(training_examples)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    print(f"\nPositive-class weight: {positive_weight.item():.3f}")

    best_validation_loss = float("inf")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_training_loss = 0.0

        random.shuffle(training_examples)

        for example in training_examples:
            embedding_tensor = torch.tensor(
                example["embeddings"], dtype=torch.float32
            ).unsqueeze(0)
            label_tensor = torch.tensor(
                example["labels"], dtype=torch.float32
            ).unsqueeze(0)

            optimizer.zero_grad()
            raw_scores = model(embedding_tensor)
            loss = loss_function(raw_scores, label_tensor)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_training_loss += loss.item()

        average_training_loss = total_training_loss / len(training_examples)
        validation_loss = evaluate_model(model, validation_examples, loss_function)

        history.append(
            {
                "epoch": epoch,
                "training_loss": average_training_loss,
                "validation_loss": validation_loss,
            }
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {average_training_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            save_checkpoint(model, epoch, validation_loss)
            print("  Saved new best checkpoint.")

    return model, history


def main():
    set_seed(RANDOM_SEED)

    if not DATASET_PATH.exists():
        print(f"Training dataset not found: {DATASET_PATH}")
        print("Run prepare_training_data.py first.")
        return

    print("Loading MiniLM sentence encoder...")
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    encoder.eval()

    print("Loading long-document training subset...")
    dataset = load_dataset(DATASET_PATH)
    print(f"Documents loaded: {len(dataset)}")

    print("\nGenerating candidate-unit embeddings and weak labels...")
    examples = prepare_examples(dataset, encoder)

    if len(examples) < 2:
        print("Not enough valid examples for training.")
        return

    training_examples, validation_examples = split_examples(examples)

    print(f"\nTraining examples: {len(training_examples)}")
    print(f"Validation examples: {len(validation_examples)}")

    print("\nTraining contextual gate ranker on CPU...")
    _, history = train_model(training_examples, validation_examples)

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

    checkpoint_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    best_epoch = min(history, key=lambda row: row["validation_loss"])

    print("\nTraining completed successfully.")
    print(
        f"Best validation loss: {best_epoch['validation_loss']:.4f} "
        f"at epoch {best_epoch['epoch']}"
    )
    print(f"Trained checkpoint: {MODEL_PATH}")
    print(f"Checkpoint size: {checkpoint_size_mb:.2f} MB")
    print(f"Training history: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
