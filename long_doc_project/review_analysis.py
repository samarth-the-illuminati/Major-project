from pathlib import Path

import numpy as np
import pandas as pd

CSV_PATH = Path("output/long_doc_benchmark_detailed.csv")
OUT_DIR = Path("output")
N_BOOT = 10000
SEED = 42

MODELS = {
    "MiniLM+MMR": "MiniLM + MMR Baseline",
    "TF-IDF": "TF-IDF Baseline",
    "Lead-N": "Lead-N Baseline",
    "Fusion": "Contextual Gate Hybrid (gate disabled)",
    "Fusion+gate": "Contextual Gate Hybrid (with gate)",
    "Fusion+hier": "Hierarchical Gate (local + global attention)",
    "Fusion (cap200)": "Contextual Gate Hybrid (gate disabled, capped @200)",
    "Fusion+gate (cap200)": "Contextual Gate Hybrid (with gate, capped @200)",
}

# (A, B): tests whether A differs from B. Positive mean difference = A higher.
PAIRS = [
    ("Fusion", "Fusion+gate"),
    ("Fusion+gate", "Fusion+hier"),
    ("Fusion", "Fusion+hier"),
    ("MiniLM+MMR", "Fusion"),
    ("MiniLM+MMR", "Fusion+gate"),
    ("MiniLM+MMR", "TF-IDF"),
    ("TF-IDF", "Fusion+gate"),
    ("Fusion (cap200)", "Fusion+gate (cap200)"),
]
METRICS = ["rouge1_f1", "rouge2_f1", "rougeL_f1"]
BAND_ORDER = ["medium (<=1500 words)", "long (1500-4000 words)", "very_long (>4000 words)"]


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p = 2 * min((boot_means <= 0).mean(), (boot_means >= 0).mean())
    return {
        "n_docs": n,
        "mean_diff": diff.mean(),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": min(p, 1.0),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def wide(df: pd.DataFrame, model: str, metric: str) -> pd.Series:
    sub = df[df["model"] == model].drop_duplicates("document_id")
    return sub.set_index("document_id")[metric]


def main() -> None:
    if not CSV_PATH.exists():
        print(f"Not found: {CSV_PATH}. Run benchmark.py first.")
        return

    df = pd.read_csv(CSV_PATH)
    df["document_id"] = df["document_id"].astype(str)
    OUT_DIR.mkdir(exist_ok=True)

    # ---------- review point 1: band sizes ----------
    ref = df.drop_duplicates("document_id")
    sizes = (
        ref.groupby("document_length_group")["document_word_count"]
        .agg(documents="count", min_words="min", median_words="median", max_words="max")
        .reindex(BAND_ORDER)
        .reset_index()
    )
    sizes["documents"] = sizes["documents"].fillna(0).astype(int)
    sizes.to_csv(OUT_DIR / "band_sizes.csv", index=False)

    print("\n=== Documents per length band (fill into Section IV) ===")
    print(sizes.to_string(index=False))
    small = sizes[sizes["documents"] < 5]
    if len(small):
        print(
            "\nWARNING: band(s) with fewer than 5 documents: "
            + ", ".join(small["document_length_group"].astype(str))
            + ". Band-level claims for these are not reliable."
        )

    # ---------- review point 3: paired bootstrap ----------
    rng = np.random.default_rng(SEED)
    rows = []
    for a_key, b_key in PAIRS:
        a_name, b_name = MODELS[a_key], MODELS[b_key]
        if a_name not in set(df["model"]) or b_name not in set(df["model"]):
            print(f"Skipping {a_key} vs {b_key}: model missing from CSV")
            continue
        for metric in METRICS:
            sa, sb = wide(df, a_name, metric), wide(df, b_name, metric)
            common = sa.index.intersection(sb.index)
            res = paired_bootstrap(sa.loc[common].to_numpy(), sb.loc[common].to_numpy(), rng)
            rows.append({"A": a_key, "B": b_key, "metric": metric, "scope": "all documents", **res})

    # gate effect inside each length band (small n: read with care)
    a_name, b_name = MODELS["Fusion"], MODELS["Fusion+gate"]
    if a_name in set(df["model"]) and b_name in set(df["model"]):
        band_of = ref.set_index("document_id")["document_length_group"]
        sa, sb = wide(df, a_name, "rouge1_f1"), wide(df, b_name, "rouge1_f1")
        for band in BAND_ORDER:
            ids = [i for i in sa.index.intersection(sb.index) if band_of.get(i) == band]
            if len(ids) < 2:
                continue
            res = paired_bootstrap(sa.loc[ids].to_numpy(), sb.loc[ids].to_numpy(), rng)
            rows.append({"A": "Fusion", "B": "Fusion+gate", "metric": "rouge1_f1", "scope": band, **res})

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "significance_tests.csv", index=False)

    out["significant_0.05"] = np.where(out["p_value"] < 0.05, "yes", "no")
    show = out[["A", "B", "metric", "scope", "n_docs", "mean_diff", "ci_low", "ci_high", "p_value", "significant_0.05"]]
    print("\n=== Paired bootstrap tests (A minus B; 10,000 resamples; 95% CI) ===")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"\n{len(out)} tests were run. With this many comparisons, treat p-values "
        "near 0.05 as weak evidence, and report ROUGE-1 as the primary metric."
    )
    print(f"\nSaved: {OUT_DIR / 'band_sizes.csv'} and {OUT_DIR / 'significance_tests.csv'}")


if __name__ == "__main__":
    main()