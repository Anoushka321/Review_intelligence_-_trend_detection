"""
sentiment_model.py
==================
Runs sentiment analysis on beauty reviews using a pre-trained HuggingFace transformer.

MODEL CHOICE — WHY THIS MODEL:
-------------------------------
We use: cardiffnlp/twitter-roberta-base-sentiment-latest

Alternatives considered:
1. distilbert-base-uncased-finetuned-sst-2-english
   → Trained on movie reviews (formal language) — poor fit for "omg this broke me out"
2. VADER (rule-based)
   → Fast but no understanding of context or negation nuance
3. cardiffnlp/twitter-roberta-base-sentiment-latest ✅ CHOSEN
   → Trained on 58M tweets — handles informal language, abbreviations, emojis
   → Produces 3 classes: positive / neutral / negative (business-friendly)
   → Pre-trained on social media = closest to Reddit/review language

HOW TRANSFORMERS WORK (simplified):
------------------------------------
RoBERTa is a transformer model. It was pre-trained on huge amounts of text
to learn language patterns. Then it was "fine-tuned" on labelled sentiment data
(tweets labelled positive/neutral/negative) so it learned to associate language
patterns with emotions.

When we run inference (make predictions), the model:
1. Tokenises our review into subword tokens
2. Passes tokens through attention layers (learns which words relate to each other)
3. Produces a probability distribution over [negative, neutral, positive]
4. We take the highest probability as the predicted label

VALIDATION:
-----------
We validate against Sephora ratings (ground truth):
- Rating 1-2 ⭐ → should predict "negative"
- Rating 3 ⭐ → should predict "neutral"
- Rating 4-5 ⭐ → should predict "positive"

This gives us accuracy, precision, recall metrics to include in the README.
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_sentiment_pipeline(config: dict):
    """
    Load the HuggingFace sentiment analysis pipeline.

    The 'pipeline' abstraction from HuggingFace is a high-level API that:
    1. Downloads the model weights (first time only, cached after)
    2. Handles tokenisation automatically
    3. Returns predictions in a simple format: [{"label": "positive", "score": 0.95}]

    We use device=-1 (CPU) for compatibility. If you have a CUDA GPU,
    change to device=0 for 10x faster inference.
    """
    try:
        from transformers import pipeline
    except ImportError:
        raise ImportError("Run: pip install transformers torch")

    model_name = config["sentiment"]["model_name"]
    logger.info(f"Loading sentiment model: {model_name}")
    logger.info("(First time? This downloads ~500MB of model weights. Cached after.)")

    sentiment_pipeline = pipeline(
        task="sentiment-analysis",
        model=model_name,
        # device=-1 means CPU. Use device=0 if you have an NVIDIA GPU
        device=-1,
        # Return scores for all labels, not just the top one
        # Useful for understanding model confidence
        return_all_scores=True,
        max_length=config["sentiment"]["max_length"],
        truncation=True
    )

    logger.info("✅ Sentiment model loaded")
    return sentiment_pipeline


def predict_sentiment_batch(
    texts: List[str],
    pipeline,
    batch_size: int = 32
) -> List[dict]:
    """
    Run sentiment inference on a list of texts in batches.

    WHY BATCHING:
    Running 200,000 reviews one-by-one is slow. Batching sends multiple
    texts to the model at once, which is more efficient (the GPU/CPU
    processes them in parallel).

    batch_size=32 is safe for most machines with 8GB+ RAM.
    Reduce to 8 if you get out-of-memory errors.

    Returns a list of dicts like:
    [
        {"label": "positive", "score": 0.92, "neg_score": 0.03, "neu_score": 0.05},
        ...
    ]
    """
    results = []

    logger.info(f"Running sentiment inference on {len(texts):,} texts (batch_size={batch_size})...")

    # tqdm creates a progress bar — important for user experience on large datasets
    for i in tqdm(range(0, len(texts), batch_size), desc="Sentiment inference"):
        batch = texts[i: i + batch_size]

        try:
            batch_results = pipeline(batch)

            for result in batch_results:
                # result is a list of dicts (one per label) because return_all_scores=True
                # e.g. [{"label": "LABEL_0", "score": 0.05},
                #       {"label": "LABEL_1", "score": 0.1},
                #       {"label": "LABEL_2", "score": 0.85}]

                # Map LABEL_0/1/2 to human-readable names
                # For cardiffnlp model: LABEL_0=negative, LABEL_1=neutral, LABEL_2=positive
                label_map = {
                    "LABEL_0": "negative",
                    "LABEL_1": "neutral",
                    "LABEL_2": "positive",
                    # Some models use direct names
                    "negative": "negative",
                    "neutral": "neutral",
                    "positive": "positive"
                }

                scores = {label_map.get(r["label"], r["label"]): r["score"] for r in result}

                predicted_label = max(scores, key=scores.get)

                results.append({
                    "sentiment_label": predicted_label,
                    "sentiment_score": scores.get(predicted_label, 0),
                    "positive_score": scores.get("positive", 0),
                    "neutral_score": scores.get("neutral", 0),
                    "negative_score": scores.get("negative", 0),
                })

        except Exception as e:
            logger.warning(f"Batch {i} failed: {e}. Filling with neutral.")
            for _ in batch:
                results.append({
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.5,
                    "positive_score": 0.33,
                    "neutral_score": 0.33,
                    "negative_score": 0.33,
                })

    return results


def validate_against_ratings(df: pd.DataFrame) -> dict:
    """
    Measure how well our model's predictions match the star ratings.

    This is the model evaluation step. We compare:
    - Our model's predicted sentiment
    - The Sephora star rating (converted to positive/neutral/negative)

    We only validate on Sephora data because Reddit doesn't have explicit ratings.

    WHY THIS MATTERS FOR INTERVIEW:
    Showing you know how to evaluate a model — not just build one —
    is what separates junior from senior data scientists.
    """
    from sklearn.metrics import classification_report, confusion_matrix

    sephora_df = df[
        (df["source"] == "sephora") &
        df["ground_truth_sentiment"].notna() &
        df["sentiment_label"].notna()
    ].copy()

    if len(sephora_df) == 0:
        logger.warning("No Sephora data with ground truth found for validation")
        return {}

    logger.info(f"\n=== Model Validation (n={len(sephora_df):,}) ===")

    report = classification_report(
        sephora_df["ground_truth_sentiment"],
        sephora_df["sentiment_label"],
        output_dict=True
    )

    # Print human-readable report
    print(classification_report(
        sephora_df["ground_truth_sentiment"],
        sephora_df["sentiment_label"]
    ))

    # Confusion matrix
    cm = confusion_matrix(
        sephora_df["ground_truth_sentiment"],
        sephora_df["sentiment_label"],
        labels=["negative", "neutral", "positive"]
    )
    logger.info(f"Confusion matrix:\n{cm}")

    return report


def compute_brand_sentiment_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate sentiment scores at the brand level.

    This produces a brand health scorecard:
    - % positive reviews
    - % negative reviews
    - Average confidence score
    - Review volume

    This is the output that would feed a Looker dashboard.
    """
    brand_col = "brand_name" if "brand_name" in df.columns else "source"

    brand_scores = df.groupby(brand_col).agg(
        total_reviews=("sentiment_label", "count"),
        positive_pct=("sentiment_label", lambda x: (x == "positive").mean() * 100),
        neutral_pct=("sentiment_label", lambda x: (x == "neutral").mean() * 100),
        negative_pct=("sentiment_label", lambda x: (x == "negative").mean() * 100),
        avg_positive_score=("positive_score", "mean"),
        avg_negative_score=("negative_score", "mean"),
        avg_rating=("rating", "mean") if "rating" in df.columns else ("sentiment_label", "count"),
    ).reset_index()

    # Brand health score: weighted combination
    # Simple formula: positive% - negative% (ranges from -100 to +100)
    brand_scores["health_score"] = (
        brand_scores["positive_pct"] - brand_scores["negative_pct"]
    ).round(1)

    brand_scores = brand_scores.sort_values("health_score", ascending=False)

    return brand_scores


def run_sentiment_analysis(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Main function: load data, run sentiment, save results."""
    config = load_config(config_path)
    processed_dir = Path(config["data"]["processed_dir"])

    # Load processed data
    input_path = processed_dir / config["data"]["combined_output_file"]
    if not input_path.exists():
        raise FileNotFoundError(f"Run text_cleaner.py first. File not found: {input_path}")

    logger.info(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df):,} reviews")

    # Load model
    sentiment_pipeline = load_sentiment_pipeline(config)
    batch_size = config["sentiment"]["batch_size"]

    # Get review texts (use cleaned version)
    texts = df["cleaned_text"].fillna("").tolist()

    # Run inference
    sentiment_results = predict_sentiment_batch(texts, sentiment_pipeline, batch_size)

    # Add results back to DataFrame
    results_df = pd.DataFrame(sentiment_results, index=df.index)
    df = pd.concat([df, results_df], axis=1)

    # Validate against Sephora ratings
    if "ground_truth_sentiment" in df.columns:
        validate_against_ratings(df)

    # Compute brand scores
    brand_scores = compute_brand_sentiment_scores(df)
    brand_scores_path = processed_dir / "brand_sentiment_scores.csv"
    brand_scores.to_csv(brand_scores_path, index=False)
    logger.info(f"Brand scores saved to {brand_scores_path}")

    # Save full results
    output_path = processed_dir / "reviews_with_sentiment.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"✅ Sentiment analysis complete. Saved to {output_path}")

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run_sentiment_analysis()
    print(f"\n=== Sentiment Distribution ===")
    print(df["sentiment_label"].value_counts(normalize=True).mul(100).round(1))
    print(f"\n=== Sample Results ===")
    sample_cols = ["cleaned_text", "sentiment_label", "sentiment_score"]
    sample_cols = [c for c in sample_cols if c in df.columns]
    print(df[sample_cols].head(5))
