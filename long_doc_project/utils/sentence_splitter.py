import re
from typing import List

import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

from nltk.tokenize import sent_tokenize


def split_sentences(text: str) -> List[str]:
    """
    Splits raw text into a list of cleaned sentences using NLTK's
    Punkt tokenizer. Collapses internal whitespace/newlines first so
    documents copied from PDFs or reports don't fragment oddly.
    """

    if not text or not text.strip():
        return []

    normalized_text = re.sub(r"\s+", " ", text).strip()

    sentences = sent_tokenize(normalized_text)

    return [sentence.strip() for sentence in sentences if sentence.strip()]
