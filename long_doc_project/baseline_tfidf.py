from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.sentence_splitter import split_sentences
from utils.text_loader import load_text_from_file


class TfidfSummarizer:
    """Sparse lexical baseline: TF-IDF sentence-similarity ranking."""

    def __init__(self, top_k: int = 3):
        self.top_k = top_k

    def summarize(self, text: str) -> List[str]:
        sentences = split_sentences(text)

        if len(sentences) <= self.top_k:
            return sentences

        vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
        matrix = vectorizer.fit_transform(sentences)
        similarity_matrix = cosine_similarity(matrix)
        scores = similarity_matrix.sum(axis=1)

        top_indices = sorted(
            sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[
                : self.top_k
            ]
        )

        return [sentences[i] for i in top_indices]


def summarize_file(input_path: str, top_k: int = 3) -> List[str]:
    text = load_text_from_file(input_path)
    summarizer = TfidfSummarizer(top_k=top_k)
    return summarizer.summarize(text)
