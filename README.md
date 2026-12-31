# Offline Lightweight Summarizer Architectures: A Comparison Study

A controlled comparison of six **offline, CPU-only extractive summarizers** on short news articles (XSum) and long government reports (GovReport). The study asks which architecture gives the best quality for its cost, whether a small learned contextual layer improves on simpler scoring, and whether that depends on document length.

Developed as a Major Project (BIS785) at The National Institute of Engineering, Mysuru. A Streamlit app demonstrates the pipeline offline.

## Key findings

All numbers come from one training run and 30 held-out test documents per dataset, so treat them as directional (see [Limitations](#limitations)).

- **GovReport (long reports):** MiniLM + MMR had the highest ROUGE-1 (0.420), but its lead over the plain Fusion pipeline (0.009) is not statistically reliable.
- **TF-IDF is hard to beat on cost:** it matched the gated pipeline on ROUGE-1 (0.3804 vs 0.3806) in about 0.04 s instead of 3.84 s per report (timings are indicative; see Limitations).
- **The learned gate did not help:** adding it lowered ROUGE-1 by 0.031 on average (95% bootstrap interval 0.015 to 0.046). The loss persisted when inference was capped at the training sequence length (0.026), and a hierarchical redesign did not recover it.
- **ROUGE-2 and ROUGE-L:** no tested difference was reliable.
- **Length dependence is untested:** the GovReport length bands hold only 1, 6 and 23 reports, so the study cannot say whether the gate's effect depends on length.
- **XSum (short articles):** TF-IDF scored highest, and the hybrid with the learned gate scored numerically below both TF-IDF and MiniLM + MMR (differences not tested for significance).

## Architectures compared

| System | Scoring signal | Trained part | Units |
|---|---|---|---|
| Lead-N | First N units | None | Candidate units |
| TF-IDF | Summed TF-IDF cosine similarity to all other sentences | None | Sentences |
| MiniLM + MMR | Semantic, keyword and position blend with MMR selection | None (pretrained encoder) | Sentences |
| Fusion | Semantic, keyword and position blend, plain top-k | None (pretrained encoder) | Candidate units |
| Fusion + gate | Fusion plus a learned GRU-style contextual score | Gate ranker (0.42 MB) | Candidate units |
| Fusion + hierarchical gate | Fusion plus a chunked gate and chunk-level attention | Gate and attention ranker | Candidate units |

The learned layer is a **GRU-style gated recurrence over sentence embeddings. It is not a Mamba or selective state-space model.** In the XSum folder the classes are still called `MambaSentenceRanker` and `LightweightSelectiveSSM` for historical reasons; the GovReport folder uses `ContextualGateRanker` and `ContextualGateLayer`.

## Results

### Experiment 2: GovReport (30 test reports, 5 units returned)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Time (s) |
|---|---|---|---|---|
| MiniLM + MMR | 0.4202 | 0.1587 | 0.2012 | 3.89 |
| Fusion | 0.4114 | 0.1595 | 0.1970 | 3.99 |
| Fusion (cap 200) | 0.3996 | 0.1540 | 0.1973 | 1.42 |
| Fusion + hierarchical gate | 0.3855 | 0.1465 | 0.1873 | 2.57 |
| Fusion + gate | 0.3806 | 0.1513 | 0.1902 | 3.84 |
| TF-IDF | 0.3804 | 0.1560 | 0.1974 | 0.04 |
| Fusion + gate (cap 200) | 0.3740 | 0.1460 | 0.1910 | 1.41 |
| Lead-N | 0.2716 | 0.1169 | 0.1693 | 0.02 |

Paired bootstrap on ROUGE-1 (A minus B, 10,000 resamples):

| Comparison | Mean | 95% interval | Reliable |
|---|---|---|---|
| Fusion − Fusion + gate | 0.0308 | 0.015 to 0.046 | Yes |
| Fusion − Fusion + gate (cap 200) | 0.0256 | 0.010 to 0.040 | Yes |
| Fusion − Fusion + hier. gate | 0.0258 | 0.009 to 0.042 | Yes |
| Fusion + gate − Fusion + hier. gate | −0.0049 | −0.019 to 0.009 | No |
| MiniLM + MMR − Fusion | 0.0088 | −0.003 to 0.021 | No |
| MiniLM + MMR − Fusion + gate | 0.0396 | 0.019 to 0.060 | Yes |
| MiniLM + MMR − TF-IDF | 0.0398 | 0.018 to 0.062 | Yes |
| TF-IDF − Fusion + gate | −0.0002 | −0.026 to 0.024 | No |

### Experiment 1: XSum (30 test articles, 3 units returned)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Time (s) |
|---|---|---|---|---|
| TF-IDF | 0.196 | 0.042 | 0.126 | 0.004 |
| MiniLM + MMR | 0.187 | 0.034 | 0.115 | 0.091 |
| Hybrid (Fusion + gate) | 0.183 | 0.031 | 0.114 | 0.089 |

## How it works

1. **Candidate units.** Text is split into sentences. Units over 60 words are split at clause punctuation and then into 60-word windows, and units under 4 words are dropped. The same routine builds training labels and summaries.
2. **Embeddings.** `sentence-transformers/all-MiniLM-L6-v2` (384-d, about 87 MB, frozen).
3. **Scores.** Four min-max normalised scores per unit: learned contextual score, cosine similarity to the mean document embedding, summed TF-IDF weight, and a linear position prior (1.0 down to 0.5).
4. **Fusion.** `score = 0.35·contextual + 0.25·semantic + 0.15·keyword + 0.10·position` (hand-set weights). With the gate off, the contextual term is a constant.
5. **Selection.** The top-k units are returned in document order.
6. **Hierarchical ranker.** Chunks of 30 units, the same gate inside each chunk, mean pooling, 4-head self-attention across chunk vectors, and a scorer over local state plus attended chunk vector.
7. **Training.** Weak labels: the top 3 (XSum) or 5 (GovReport) units by embedding similarity to the reference summary are positives. Weighted BCE, Adam at 0.001, 15 epochs, one document per step, 80/20 validation split, best-validation checkpoint, seed 42.

## Repository layout

Adjust to match your actual folders.

```
.
├── README.md
├── requirements.txt
├── xsum_experiment/             # Experiment 1 and the Streamlit demo
│   ├── app.py
│   ├── contextual_summarizer.py
│   ├── baseline_tfidf.py
│   ├── semantic_mmr_baseline.py
│   ├── prepare_training_data.py
│   ├── prepare_evaluation_data.py
│   ├── train_contextual_ranker.py
│   ├── benchmark.py
│   ├── benchmark_ablation.py
│   ├── analyze_length_results.py
│   └── utils/
└── govreport_experiment/        # Experiment 2
    ├── contextual_gate_summarizer.py
    ├── hierarchical_gate_summarizer.py
    ├── baseline_tfidf.py
    ├── semantic_mmr_baseline.py
    ├── prepare_training_data.py
    ├── prepare_evaluation_data.py
    ├── train_ranker.py
    ├── train_hierarchical_ranker.py
    ├── benchmark.py
    ├── review_analysis.py
    └── utils/
```

`data/`, `models/` and `output/` are generated at run time and should not be committed.

## Installation

Python 3.10 or later. No GPU is needed.

```bash
pip install nltk pandas numpy scikit-learn sentence-transformers torch rouge-score psutil datasets PyMuPDF streamlit
python -m nltk.downloader punkt punkt_tab
```

(`streamlit` is only needed for the demo app.)

**First-time setup.** The scripts set `HF_HUB_OFFLINE=1`, so the encoder must already be cached. Run this once while online:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

The `prepare_*` scripts download the datasets (`EdinburghNLP/xsum` and `ccdv/govreport-summarization`) from Hugging Face.

## Usage

### Experiment 2: GovReport

Run inside `govreport_experiment/`:

```bash
python prepare_training_data.py        # 150 training reports
python prepare_evaluation_data.py      # 30 test reports
python train_ranker.py                 # flat gate  -> models/contextual_ranker.pt
python train_hierarchical_ranker.py    # hierarchical -> models/hierarchical_ranker.pt
python benchmark.py                    # all configurations -> output/*.csv
python review_analysis.py              # band sizes and paired bootstrap tests
```

Training is the slow step on CPU. For a quick smoke test, lower `NUMBER_OF_TRAINING_EXAMPLES` in `prepare_training_data.py` and `EPOCHS` in the training scripts.

### Experiment 1: XSum and demo app

Run inside `xsum_experiment/`:

```bash
python prepare_training_data.py        # 300 training articles
python prepare_evaluation_data.py      # 30 test articles
python train_contextual_ranker.py      # -> models/contextual_ranker.pt
python benchmark.py                    # baselines vs hybrid
python benchmark_ablation.py           # add signals one at a time
python analyze_length_results.py       # results by document length
streamlit run app.py                   # offline demo (needs the checkpoint)
```

The app accepts TXT or PDF files, lets you choose 1 to 10 summary sentences, and shows the per-sentence score table with CSV and TXT downloads.

## Resource footprint

| Item | Size |
|---|---|
| Trained ranker checkpoint | about 0.42 MB |
| MiniLM encoder | about 87 MB |
| Process memory with the encoder loaded | about 650 to 700 MB (mostly the PyTorch runtime and libraries, not the ranker) |

## Limitations

- Each test set has 30 documents, and the GovReport length bands hold only 1, 6 and 23 reports.
- Each model was trained once (no repeated seeds), and the XSum differences were not tested for significance.
- Every system returns a fixed number of units that is not matched to the reference length.
- TF-IDF and MiniLM + MMR use whole sentences, while the other systems use candidate units, and generated-summary lengths were not recorded.
- The fusion weights are hand-set, and the flat gate was trained on reports truncated to 200 units.
- MiniLM + MMR and Fusion differ in both selection method and weights, and the gate was never evaluated on its own.
- Timings were measured on a machine that was not idle.
- TextRank is not among the baselines. Only one long-document dataset was used, and only extractive systems were studied.

## Authors

Samarth N, Niranjan M, Prajwal Mallaya and Ravishankar C, under the guidance of Dr. Shashank Dhananjaya, Department of Information Science and Engineering, The National Institute of Engineering, Mysuru.

## License

No license has been chosen yet. Add a `LICENSE` file before sharing the code publicly.

## References

- C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries," 2004.
- N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP-IJCNLP, 2019.
- W. Wang et al., "MiniLM: Deep self-attention distillation," NeurIPS, 2020.
- J. Carbonell and J. Goldstein, "The use of MMR, diversity-based reranking," SIGIR, 1998.
- S. Narayan, S. B. Cohen and M. Lapata, "Don't give me the details, just the summary!" EMNLP, 2018 (XSum).
- L. Huang et al., "Efficient attentions for long document summarization," NAACL-HLT, 2021 (GovReport).
- A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," arXiv:2312.00752, 2023 (context only; not implemented here).
