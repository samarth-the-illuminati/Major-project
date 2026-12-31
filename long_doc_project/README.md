# Long-Document Contextual Gate Experiment

Tests whether the learned contextual gating layer (same architecture as
the short-document XSum project) behaves differently on genuinely long
documents (GovReport, thousands of words) compared to short news
articles.

## What this is testing

The gate here is a plain GRU-style sequential recurrence — it is
**not** a formal Mamba selective state-space implementation (no
input-dependent state matrices, no selective scan, no parallel scan).
That distinction matters most on long sequences: a true selective SSM
is designed specifically to preserve long-range information without
degradation, while a plain gated recurrence is known to have exactly
the opposite problem (information dilution over long sequences).

This experiment does not implement real Mamba. It tests a more modest,
answerable question: **does this specific contextual gate's benefit
(if any) grow, shrink, or reverse as document length increases**,
compared to non-recurrent baselines (TF-IDF, semantic mean-pooling)?
Either outcome is a reportable finding — see benchmark.py's
"with gate" vs "gate disabled" comparison, which isolates the gate's
contribution directly.

## Setup

```
pip install -r requirements.txt --break-system-packages
python -m nltk.downloader punkt punkt_tab
```

## Run order

```
python prepare_training_data.py
python prepare_evaluation_data.py
python train_ranker.py
python benchmark.py
```

`benchmark.py` produces three CSVs in `output/`:
- `long_doc_benchmark_detailed.csv` — per-document results
- `long_doc_benchmark_overall.csv` — averaged across all documents
- `long_doc_benchmark_by_length.csv` — **the key result**: ROUGE broken
  down by document-length band, so you can see whether the gate's
  relative performance changes as documents get longer

## Dataset note

Defaults to `ccdv/govreport-summarization` (long government reports).
If that's slow/unavailable in your environment, switch
`DATASET_NAME`/`DATASET_CONFIG` in both `prepare_training_data.py` and
`prepare_evaluation_data.py` to `"cnn_dailymail"` / `"3.0.0"` for a
more moderate-length (but still longer-than-XSum) fallback.

## Known limitations to state in the report regardless of result

- Trained on ~150 documents — small, same caveat as the original
  project.
- `MAX_CANDIDATES_PER_DOCUMENT = 200` in `train_ranker.py` truncates
  very long documents for CPU tractability — report how many documents
  this affected (printed during training).
- Position-score decay was tuned implicitly for short news lede
  structure; it is not re-validated for long-document structure here.
  Consider ablating `use_position_relevance=False` separately if time
  allows.
