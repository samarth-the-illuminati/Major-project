import os
import re

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.sentence_splitter import split_sentences
from utils.text_loader import load_text_from_file


MAX_CANDIDATE_WORDS = 60
MIN_CANDIDATE_WORDS = 4


class ContextualGateLayer(nn.Module):
    """
    Lightweight learned contextual gating layer.

    This is a simple GRU-style gated recurrent layer applied over a
    sequence of sentence embeddings. It is explicitly NOT a formal
    implementation of the published Mamba selective state-space
    architecture (no input-dependent state matrices, no selective
    scan). It is a plain sequential gate: at each step it produces a
    candidate hidden state and blends it with the previous state
    using a learned gate.

    Because it processes the sequence with a Python for-loop, it is
    O(sequence_length) sequential steps with no parallel scan — this
    is a known limitation when testing on long documents, and is the
    central caveat behind the long-document experiment this project
    is built for: does a plain gated recurrence's benefit hold up (or
    degrade) as sequence length grows, compared to a true selective
    state-space design?
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.state_candidate = nn.Linear(hidden_dim, hidden_dim)
        self.update_gate = nn.Linear(hidden_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = torch.tanh(self.input_projection(x))

        batch_size, sequence_length, hidden_dim = projected.shape

        state = torch.zeros(
            batch_size,
            hidden_dim,
            dtype=projected.dtype,
            device=projected.device,
        )

        outputs = []

        for time_step in range(sequence_length):
            current_input = projected[:, time_step, :]

            candidate = torch.tanh(self.state_candidate(current_input))
            gate = torch.sigmoid(self.update_gate(current_input))

            state = gate * candidate + (1.0 - gate) * state
            outputs.append(state.unsqueeze(1))

        sequence_output = torch.cat(outputs, dim=1)
        sequence_output = self.output_projection(sequence_output)

        return self.norm(sequence_output + projected)


class ContextualGateRanker(nn.Module):
    """
    Trained sentence-importance ranker built on top of the contextual
    gate layer. Outputs one raw logit per candidate unit.
    """

    def __init__(self, input_dim: int = 384, hidden_dim: int = 128):
        super().__init__()

        self.gate = ContextualGateLayer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
        )

        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        contextual_embeddings = self.gate(embeddings)
        raw_scores = self.scorer(contextual_embeddings).squeeze(-1)
        return raw_scores


def normalize_scores(values: np.ndarray) -> np.ndarray:
    """Min-max normalizes a vector of scores."""

    values = np.asarray(values, dtype=np.float32)

    if len(values) == 0:
        return values

    minimum = values.min()
    maximum = values.max()

    if maximum - minimum < 1e-8:
        return np.ones_like(values)

    return (values - minimum) / (maximum - minimum)


def clean_candidate_text(text: str) -> str:
    """Removes bracketed citation markers and normalizes whitespace."""

    text = re.sub(r"\[[^\]]{1,30}\]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def split_long_sentence(
    sentence: str,
    maximum_words: int = MAX_CANDIDATE_WORDS,
) -> List[str]:
    """
    Splits abnormally long sentences into smaller candidate chunks,
    preferring punctuation boundaries before falling back to fixed
    word-count chunks. Long documents are far more likely than short
    news articles to contain run-on or list-like sentences, so this
    matters more here than it did on XSum.
    """

    cleaned_sentence = clean_candidate_text(sentence)

    if not cleaned_sentence:
        return []

    words = cleaned_sentence.split()

    if len(words) <= maximum_words:
        return [cleaned_sentence]

    pieces = re.split(r"(?<=[.;:!?])\s+|(?<=—)\s+", cleaned_sentence)

    output_chunks = []

    for piece in pieces:
        piece = piece.strip()

        if not piece:
            continue

        piece_words = piece.split()

        if len(piece_words) <= maximum_words:
            output_chunks.append(piece)
            continue

        for start in range(0, len(piece_words), maximum_words):
            chunk_words = piece_words[start:start + maximum_words]
            chunk = " ".join(chunk_words).strip()

            if chunk:
                output_chunks.append(chunk)

    return output_chunks


def create_candidate_units(
    text: str,
    maximum_words: int = MAX_CANDIDATE_WORDS,
    minimum_words: int = MIN_CANDIDATE_WORDS,
) -> List[str]:
    """
    Creates clean, length-bounded extractive candidate units from raw
    text. Used identically at training time (for weak-label
    generation) and inference time, so the ranker never sees a
    candidate distribution at inference that it didn't also see
    during training.
    """

    raw_sentences = split_sentences(text)

    all_candidates = []

    for sentence in raw_sentences:
        all_candidates.extend(
            split_long_sentence(sentence, maximum_words=maximum_words)
        )

    if not all_candidates:
        return []

    filtered_candidates = [
        candidate
        for candidate in all_candidates
        if len(candidate.split()) >= minimum_words
    ]

    return filtered_candidates if filtered_candidates else all_candidates


def calculate_semantic_scores(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity of each candidate to the whole-document mean embedding."""

    document_embedding = embeddings.mean(axis=0, keepdims=True)
    scores = cosine_similarity(embeddings, document_embedding).reshape(-1)

    return normalize_scores(scores)


def calculate_keyword_scores(candidates: List[str]) -> np.ndarray:
    """TF-IDF-based keyword importance per candidate unit."""

    try:
        vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
        matrix = vectorizer.fit_transform(candidates)
        scores = np.asarray(matrix.sum(axis=1)).reshape(-1)

        return normalize_scores(scores)

    except ValueError:
        return np.ones(len(candidates), dtype=np.float32)


def calculate_position_scores(candidate_count: int) -> np.ndarray:
    """
    Weak preference for earlier candidates (1.0 -> 0.5 linearly).

    Note for long documents: this linear decay was tuned implicitly
    on short news articles where "early = lede = important" is a
    strong prior. On long/report-style documents that prior is much
    weaker (important content is often in the middle or a discussion
    section), so this component is worth ablating separately on long
    text rather than assumed to transfer.
    """

    if candidate_count <= 1:
        return np.ones(candidate_count, dtype=np.float32)

    positions = np.arange(candidate_count, dtype=np.float32)

    return 1.0 - 0.5 * (positions / (candidate_count - 1))


def calculate_contextual_scores(
    embeddings: np.ndarray,
    ranker: ContextualGateRanker,
) -> np.ndarray:
    """Learned contextual importance scores from the trained ranker."""

    embedding_tensor = torch.tensor(embeddings, dtype=torch.float32).unsqueeze(0)

    with torch.inference_mode():
        raw_scores = ranker(embedding_tensor).squeeze(0).numpy()

    return normalize_scores(raw_scores)


def select_top_k_candidates(
    relevance_scores: np.ndarray,
    top_k: int,
) -> List[int]:
    """Selects top-scoring candidates, restoring original document order."""

    candidate_count = len(relevance_scores)
    selected_count = min(top_k, candidate_count)

    selected_indices = np.argsort(relevance_scores)[-selected_count:]

    return sorted(int(index) for index in selected_indices)


def lead_n_summarize(document: str, max_sentences: int = 3) -> str:
    """Lead-N baseline over bounded candidate units."""

    candidates = create_candidate_units(document)

    return " ".join(candidates[:max_sentences])


def extractive_summarize(
    document: str,
    encoder: SentenceTransformer,
    ranker: ContextualGateRanker,
    max_sentences: int = 3,
    use_contextual_relevance: bool = True,
    use_semantic_relevance: bool = True,
    use_keyword_relevance: bool = True,
    use_position_relevance: bool = True,
    max_candidates: int = None,
) -> str:
    """
    Runs the configurable ranking pipeline. All four relevance
    components can be toggled independently for ablation, including
    disabling the contextual gate entirely (use_contextual_relevance)
    which the short-document project did not support — useful for a
    clean "with gate vs without gate" long-document comparison.

    max_candidates: if set, truncates the candidate sequence to this
    length BEFORE scoring. Used to test whether the gate's degradation
    on long documents is caused by the architecture itself, or simply
    by evaluating on sequence lengths it never saw during training
    (training used MAX_CANDIDATES_PER_DOCUMENT = 200 in
    train_ranker.py). Passing max_candidates=200 here puts inference
    back inside the gate's trained length range, isolating that
    confound. Leave as None for the original, uncapped behavior.
    """

    candidates = create_candidate_units(document)

    if max_candidates is not None:
        candidates = candidates[:max_candidates]

    if not candidates:
        return ""

    if len(candidates) <= max_sentences:
        return " ".join(candidates)

    embeddings = encoder.encode(
        candidates,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    if use_contextual_relevance:
        contextual_scores = calculate_contextual_scores(
            embeddings=embeddings,
            ranker=ranker,
        )
    else:
        contextual_scores = np.ones(len(candidates), dtype=np.float32)

    semantic_scores = (
        calculate_semantic_scores(embeddings)
        if use_semantic_relevance
        else np.ones(len(candidates), dtype=np.float32)
    )

    keyword_scores = (
        calculate_keyword_scores(candidates)
        if use_keyword_relevance
        else np.ones(len(candidates), dtype=np.float32)
    )

    position_scores = (
        calculate_position_scores(len(candidates))
        if use_position_relevance
        else np.ones(len(candidates), dtype=np.float32)
    )

    relevance_scores = (
        0.35 * contextual_scores
        + 0.25 * semantic_scores
        + 0.15 * keyword_scores
        + 0.10 * position_scores
    )

    selected_indices = select_top_k_candidates(
        relevance_scores=relevance_scores,
        top_k=max_sentences,
    )

    return " ".join(candidates[index] for index in selected_indices)


class ContextualGateSummarizer:
    """
    Final hybrid summarizer: MiniLM embeddings + trained contextual
    gate ranker + semantic relevance + TF-IDF keyword importance +
    sentence-position relevance.
    """

    def __init__(
        self,
        top_k: int = 3,
        transformer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        hidden_dim: int = 128,
        model_path: str = "models/contextual_ranker.pt",
    ):
        self.top_k = top_k

        self.encoder = SentenceTransformer(transformer_name)
        self.encoder.eval()

        checkpoint_path = Path(model_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained contextual-ranking checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        input_dim = checkpoint.get("embedding_dim", 384)
        checkpoint_hidden_dim = checkpoint.get("hidden_dim", hidden_dim)

        self.model = ContextualGateRanker(
            input_dim=input_dim,
            hidden_dim=checkpoint_hidden_dim,
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        print(f"Loaded trained contextual ranker from: {checkpoint_path}")

    def rank_candidates(
        self,
        candidates: List[str],
    ) -> Tuple[List[int], Dict[str, np.ndarray]]:
        embeddings = self.encoder.encode(
            candidates,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        contextual_scores = calculate_contextual_scores(
            embeddings=embeddings,
            ranker=self.model,
        )

        semantic_scores = calculate_semantic_scores(embeddings)
        keyword_scores = calculate_keyword_scores(candidates)
        position_scores = calculate_position_scores(len(candidates))

        combined_scores = (
            0.35 * contextual_scores
            + 0.25 * semantic_scores
            + 0.15 * keyword_scores
            + 0.10 * position_scores
        )

        selected_indices = select_top_k_candidates(
            relevance_scores=combined_scores,
            top_k=self.top_k,
        )

        score_details = {
            "contextual_score": contextual_scores,
            "semantic_score": semantic_scores,
            "keyword_score": keyword_scores,
            "position_score": position_scores,
            "combined_score": combined_scores,
        }

        return selected_indices, score_details

    def summarize(self, text: str) -> Tuple[List[str], pd.DataFrame]:
        candidates = create_candidate_units(text)

        if not candidates:
            return [], pd.DataFrame()

        if len(candidates) <= self.top_k:
            result = pd.DataFrame(
                {
                    "candidate_index": range(len(candidates)),
                    "candidate_text": candidates,
                    "selected": [True] * len(candidates),
                }
            )
            return candidates, result

        selected_indices, score_details = self.rank_candidates(candidates)
        selected_set = set(selected_indices)

        result = pd.DataFrame(
            {
                "candidate_index": range(len(candidates)),
                "candidate_text": candidates,
                "word_count": [len(c.split()) for c in candidates],
                "contextual_score": score_details["contextual_score"],
                "semantic_score": score_details["semantic_score"],
                "keyword_score": score_details["keyword_score"],
                "position_score": score_details["position_score"],
                "combined_score": score_details["combined_score"],
                "selected": [i in selected_set for i in range(len(candidates))],
            }
        )

        summary = [candidates[index] for index in selected_indices]

        return summary, result


def summarize_file(input_path: str, top_k: int = 3) -> Tuple[List[str], pd.DataFrame]:
    text = load_text_from_file(input_path)
    summarizer = ContextualGateSummarizer(top_k=top_k)
    return summarizer.summarize(text)
