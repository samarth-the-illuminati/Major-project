import gc
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pandas as pd
import psutil
import torch
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

from baseline_tfidf import TfidfSummarizer
from semantic_mmr_baseline import SemanticMMRSummarizer
from contextual_gate_summarizer import (
    ContextualGateRanker,
    create_candidate_units,
    extractive_summarize,
    lead_n_summarize,
)
from hierarchical_gate_summarizer import HierarchicalGateRanker


EVALUATION_FILE = Path("data/evaluation/long_doc_test_dataset.json")
MODEL_PATH = Path("models/contextual_ranker.pt")
HIERARCHICAL_MODEL_PATH = Path("models/hierarchical_ranker.pt")
OUTPUT_DIR = Path("output")

NUMBER_OF_DOCUMENTS = 30
SUMMARY_SENTENCES = 5  # long documents typically need longer summaries
                        # than XSum's 3-sentence convention

PROCESS = psutil.Process(os.getpid())

ROUGE_SCORER = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)


def load_evaluation_data() -> List[Dict]:
    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data[:NUMBER_OF_DOCUMENTS]


def get_rss_memory_mb() -> float:
    return PROCESS.memory_info().rss / (1024 * 1024)


def calculate_rouge(prediction: str, reference: str) -> Dict[str, float]:
    scores = ROUGE_SCORER.score(reference, prediction)

    return {
        "rouge1_f1": scores["rouge1"].fmeasure,
        "rouge2_f1": scores["rouge2"].fmeasure,
        "rougeL_f1": scores["rougeL"].fmeasure,
    }


def classify_document_length(word_count: int) -> str:
    """
    Length bands calibrated for long-document evaluation, not XSum's
    short-news bands. Adjust these if your dataset's distribution
    differs substantially.
    """

    if word_count <= 1500:
        return "medium (<=1500 words)"

    if word_count <= 4000:
        return "long (1500-4000 words)"

    return "very_long (>4000 words)"


def run_tfidf(model: TfidfSummarizer, document: str) -> List[str]:
    return model.summarize(document)


def run_semantic(model: SemanticMMRSummarizer, document: str) -> List[str]:
    return model.summarize(document)


def run_lead_n(document: str) -> List[str]:
    summary_text = lead_n_summarize(document, max_sentences=SUMMARY_SENTENCES)
    return create_candidate_units(summary_text)


def run_contextual_with_gate(
    encoder: SentenceTransformer,
    ranker: ContextualGateRanker,
    document: str,
) -> List[str]:
    summary_text = extractive_summarize(
        document=document,
        encoder=encoder,
        ranker=ranker,
        max_sentences=SUMMARY_SENTENCES,
        use_contextual_relevance=True,
    )
    return create_candidate_units(summary_text)


def run_contextual_without_gate(
    encoder: SentenceTransformer,
    ranker: ContextualGateRanker,
    document: str,
) -> List[str]:
    """
    Same pipeline, gate disabled (contextual score excluded). This is
    the direct "with gate vs without gate" comparison on long text
    that the short-document project never isolated cleanly.
    """
    summary_text = extractive_summarize(
        document=document,
        encoder=encoder,
        ranker=ranker,
        max_sentences=SUMMARY_SENTENCES,
        use_contextual_relevance=False,
    )
    return create_candidate_units(summary_text)


# Must match MAX_CANDIDATES_PER_DOCUMENT in train_ranker.py — this is
# the sequence length the gate actually saw during training.
TRAINED_CANDIDATE_LIMIT = 200


def run_contextual_with_gate_capped(
    encoder: SentenceTransformer,
    ranker: ContextualGateRanker,
    document: str,
) -> List[str]:
    """
    Same as run_contextual_with_gate, but truncates the candidate
    sequence to TRAINED_CANDIDATE_LIMIT before scoring — i.e. the gate
    only ever sees a sequence length it was actually trained on.

    Purpose (Option A — isolating architecture vs. training exposure):
    compare this against run_contextual_without_gate_capped on the
    same length bands. If the with-gate/without-gate gap shrinks or
    disappears once both are capped, the earlier degradation was
    mainly a distribution-shift effect (gate never trained on
    sequences this long). If the gap persists even within the
    trained length range, that points to a genuine architectural
    limitation of the gate itself, independent of exposure.
    """
    summary_text = extractive_summarize(
        document=document,
        encoder=encoder,
        ranker=ranker,
        max_sentences=SUMMARY_SENTENCES,
        use_contextual_relevance=True,
        max_candidates=TRAINED_CANDIDATE_LIMIT,
    )
    return create_candidate_units(summary_text)


def run_contextual_without_gate_capped(
    encoder: SentenceTransformer,
    ranker: ContextualGateRanker,
    document: str,
) -> List[str]:
    """
    Gate disabled, same TRAINED_CANDIDATE_LIMIT truncation applied —
    the fair control for run_contextual_with_gate_capped. Both see
    the identical candidate set; only the gate's contribution differs.
    """
    summary_text = extractive_summarize(
        document=document,
        encoder=encoder,
        ranker=ranker,
        max_sentences=SUMMARY_SENTENCES,
        use_contextual_relevance=False,
        max_candidates=TRAINED_CANDIDATE_LIMIT,
    )
    return create_candidate_units(summary_text)


def run_hierarchical_gate(
    encoder: SentenceTransformer,
    ranker: HierarchicalGateRanker,
    document: str,
) -> List[str]:
    """
    Uses the same extractive_summarize pipeline unchanged — it only
    needs a ranker object whose forward() takes embeddings and
    returns per-candidate scores, which HierarchicalGateRanker
    satisfies just like ContextualGateRanker does. No truncation
    applied: the hierarchical design is specifically meant to remain
    stable on long, uncapped sequences.
    """
    summary_text = extractive_summarize(
        document=document,
        encoder=encoder,
        ranker=ranker,
        max_sentences=SUMMARY_SENTENCES,
        use_contextual_relevance=True,
    )
    return create_candidate_units(summary_text)


def benchmark_model(
    model_name: str,
    runner: Callable[[str], List[str]],
    evaluation_data: List[Dict],
) -> List[Dict]:
    print(f"\nBenchmarking: {model_name}")

    rows = []

    for index, item in enumerate(evaluation_data, start=1):
        document = item["document"]
        reference = item["summary"]
        word_count = item.get("document_word_count", len(document.split()))

        gc.collect()
        memory_before_mb = get_rss_memory_mb()
        start_time = time.perf_counter()

        summary_sentences = runner(document)

        elapsed_seconds = time.perf_counter() - start_time
        memory_after_mb = get_rss_memory_mb()

        generated_summary = " ".join(summary_sentences)
        rouge_values = calculate_rouge(generated_summary, reference)

        rows.append(
            {
                "model": model_name,
                "document_id": item["id"],
                "document_word_count": word_count,
                "document_length_group": classify_document_length(word_count),
                "inference_time_seconds": elapsed_seconds,
                "ram_delta_mb": memory_after_mb - memory_before_mb,
                **rouge_values,
            }
        )

        print(
            f"[{index:02d}/{len(evaluation_data)}] "
            f"{item['id']} | {word_count} words | "
            f"{elapsed_seconds:.3f}s | ROUGE-L: {rouge_values['rougeL_f1']:.3f}"
        )

    return rows


def main():
    if not EVALUATION_FILE.exists():
        print(f"Evaluation file not found: {EVALUATION_FILE}")
        print("Run prepare_evaluation_data.py first.")
        return

    if not MODEL_PATH.exists():
        print(f"Trained checkpoint not found: {MODEL_PATH}")
        print("Run train_ranker.py first.")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)

    evaluation_data = load_evaluation_data()

    if not evaluation_data:
        print("No evaluation examples found.")
        return

    print(f"Loaded {len(evaluation_data)} evaluation documents.")

    print("\nLoading models...")
    tfidf_model = TfidfSummarizer(top_k=SUMMARY_SENTENCES)
    semantic_model = SemanticMMRSummarizer(top_k=SUMMARY_SENTENCES)

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    encoder.eval()

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    ranker = ContextualGateRanker(
        input_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
    )
    ranker.load_state_dict(checkpoint["model_state_dict"])
    ranker.eval()

    hierarchical_ranker = None

    if HIERARCHICAL_MODEL_PATH.exists():
        hierarchical_checkpoint = torch.load(
            HIERARCHICAL_MODEL_PATH, map_location="cpu", weights_only=True
        )
        hierarchical_ranker = HierarchicalGateRanker(
            input_dim=hierarchical_checkpoint["embedding_dim"],
            hidden_dim=hierarchical_checkpoint["hidden_dim"],
            chunk_size=hierarchical_checkpoint.get("chunk_size", 25),
        )
        hierarchical_ranker.load_state_dict(
            hierarchical_checkpoint["model_state_dict"]
        )
        hierarchical_ranker.eval()
        print(f"Loaded hierarchical checkpoint: {HIERARCHICAL_MODEL_PATH}")
    else:
        print(
            f"Hierarchical checkpoint not found ({HIERARCHICAL_MODEL_PATH}) — "
            "skipping that configuration. Run train_hierarchical_ranker.py first "
            "if you want to include it."
        )

    all_rows = []

    configurations: List[Tuple[str, Callable[[str], List[str]]]] = [
        ("TF-IDF Baseline", lambda doc: run_tfidf(tfidf_model, doc)),
        ("Lead-N Baseline", run_lead_n),
        ("MiniLM + MMR Baseline", lambda doc: run_semantic(semantic_model, doc)),
        (
            "Contextual Gate Hybrid (with gate)",
            lambda doc: run_contextual_with_gate(encoder, ranker, doc),
        ),
        (
            "Contextual Gate Hybrid (gate disabled)",
            lambda doc: run_contextual_without_gate(encoder, ranker, doc),
        ),
        (
            "Contextual Gate Hybrid (with gate, capped @200)",
            lambda doc: run_contextual_with_gate_capped(encoder, ranker, doc),
        ),
        (
            "Contextual Gate Hybrid (gate disabled, capped @200)",
            lambda doc: run_contextual_without_gate_capped(encoder, ranker, doc),
        ),
    ]

    if hierarchical_ranker is not None:
        configurations.append(
            (
                "Hierarchical Gate (local + global attention)",
                lambda doc: run_hierarchical_gate(encoder, hierarchical_ranker, doc),
            )
        )

    for model_name, runner in configurations:
        all_rows.extend(benchmark_model(model_name, runner, evaluation_data))

    dataframe = pd.DataFrame(all_rows)

    detailed_path = OUTPUT_DIR / "long_doc_benchmark_detailed.csv"
    dataframe.to_csv(detailed_path, index=False)

    overall_average = (
        dataframe.groupby("model")[
            ["inference_time_seconds", "ram_delta_mb", "rouge1_f1", "rouge2_f1", "rougeL_f1"]
        ]
        .mean()
        .reset_index()
    )

    by_length_group = (
        dataframe.groupby(["model", "document_length_group"], observed=True)[
            ["rouge1_f1", "rouge2_f1", "rougeL_f1"]
        ]
        .mean()
        .reset_index()
    )

    overall_path = OUTPUT_DIR / "long_doc_benchmark_overall.csv"
    by_length_path = OUTPUT_DIR / "long_doc_benchmark_by_length.csv"

    overall_average.to_csv(overall_path, index=False)
    by_length_group.to_csv(by_length_path, index=False)

    print("\nBenchmark completed.")
    print(f"Detailed results: {detailed_path}")
    print(f"Overall averages: {overall_path}")
    print(f"By document-length group: {by_length_path}")

    print("\nOverall Average Results:\n")
    print(overall_average.to_string(index=False, float_format="%.4f"))

    print("\nResults By Document-Length Group (this is the key comparison):\n")
    print(by_length_group.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
