"""
quality_flagger.py
==================
Detects quality issues and flags products that may need attention.

THE BUSINESS PROBLEM:
----------------------
Brands often find out about product problems TOO LATE:
- A foundation causes breakouts → angry Reddit posts → viral Twitter thread
  → mainstream press coverage → damage to brand reputation

This module provides an EARLY WARNING SYSTEM. It combines:
1. Rule-based flags: Keyword matching for known quality signals
2. Sentiment anomaly detection: Products with unusually high negative sentiment
3. Volume spike detection: Sudden surge in reviews (often indicates a viral issue)

HOW EACH FLAG TYPE WORKS:
--------------------------

FLAG TYPE 1 — KEYWORD FLAGS:
These are simple but effective. If the word "broke out" or "allergic reaction"
appears in a review, it's almost certainly a quality concern regardless of
the overall sentiment score.

FLAG TYPE 2 — SENTIMENT ANOMALY:
We look at each product's negative sentiment rate. If it's > threshold (e.g. 35%),
that's a flag. We use a z-score to identify which products are UNUSUALLY negative
compared to their category peers.

FLAG TYPE 3 — VOLUME SPIKES:
If a product normally gets 50 reviews/month but suddenly gets 300 in a week,
something happened. Either it went viral (good) or there's a problem (bad).
We use z-score statistics to detect these spikes.

WHY Z-SCORES:
Z-score = (value - mean) / standard deviation
A z-score of 2.5 means "this value is 2.5 standard deviations above average"
Which roughly means "this is more extreme than 99% of normal variation"
→ Very unlikely to be random noise → Worth investigating
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def flag_keyword_issues(df: pd.DataFrame, quality_keywords: list) -> pd.DataFrame:
    """
    Flag reviews that contain quality-related keywords.

    This is a fast, interpretable first-pass filter.
    For each review, we store WHICH keywords were found —
    not just a binary flag — so the alert is actionable.
    """
    df = df.copy()

    # quality_keywords_found may already exist from text_cleaner.py
    if "quality_keywords_found" not in df.columns:
        df["quality_keywords_found"] = df["cleaned_text"].apply(
            lambda t: [kw for kw in quality_keywords if kw.lower() in str(t).lower()]
            if pd.notna(t) else []
        )
        df["has_quality_flag"] = df["quality_keywords_found"].apply(lambda x: len(x) > 0)

    flagged = df["has_quality_flag"].sum()
    logger.info(f"Keyword flags: {flagged:,} reviews ({flagged/len(df)*100:.1f}%)")

    return df


def compute_product_sentiment_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-product sentiment statistics.

    Output includes:
    - negative_rate: Fraction of reviews that are negative
    - neg_rate_zscore: How abnormal this negative rate is vs all products
    - review_count: Volume (controls for noise — 1 negative review ≠ crisis)
    - avg_positive_score: Average model confidence for positive class
    """
    product_col = "product_name"
    if product_col not in df.columns or "sentiment_label" not in df.columns:
        logger.warning("Missing product_name or sentiment_label columns")
        return pd.DataFrame()

    # Only consider products with enough reviews to be statistically meaningful
    min_reviews = 5
    product_counts = df[product_col].value_counts()
    valid_products = product_counts[product_counts >= min_reviews].index
    df_valid = df[df[product_col].isin(valid_products)]

    # Compute per-product stats
    stats = df_valid.groupby(product_col).agg(
        review_count=("sentiment_label", "count"),
        negative_rate=("sentiment_label", lambda x: (x == "negative").mean()),
        positive_rate=("sentiment_label", lambda x: (x == "positive").mean()),
        avg_rating=("rating", "mean") if "rating" in df.columns else ("review_count", "first"),
        brand_name=("brand_name", "first") if "brand_name" in df.columns else ("review_count", "first"),
    ).reset_index()

    # Compute z-scores for negative rate
    # Z-score tells us: is this product's negative rate unusual vs the whole catalogue?
    mean_neg_rate = stats["negative_rate"].mean()
    std_neg_rate = stats["negative_rate"].std()

    if std_neg_rate > 0:
        stats["neg_rate_zscore"] = (
            (stats["negative_rate"] - mean_neg_rate) / std_neg_rate
        )
    else:
        stats["neg_rate_zscore"] = 0

    stats = stats.sort_values("neg_rate_zscore", ascending=False)

    return stats


def detect_volume_spikes(
    df: pd.DataFrame,
    window_days: int = 7,
    zscore_threshold: float = 2.5
) -> pd.DataFrame:
    """
    Detect products with sudden spikes in review volume.

    A spike might mean:
    - A viral social post (good or bad)
    - A product was featured in a YouTube review
    - A quality issue is spreading on social media

    We compare recent volume (last 7 days) to the historical baseline.

    Args:
        window_days: "Recent" window to compare against baseline
        zscore_threshold: How many std deviations above baseline = spike

    Returns:
        DataFrame of products with detected volume spikes
    """
    if "created_at" not in df.columns or "product_name" not in df.columns:
        logger.warning("Missing created_at or product_name for spike detection")
        return pd.DataFrame()

    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df[df["created_at"].notna()]

    if len(df) == 0:
        return pd.DataFrame()

    max_date = df["created_at"].max()
    recent_cutoff = max_date - timedelta(days=window_days)

    # Split into recent vs historical
    recent = df[df["created_at"] >= recent_cutoff]
    historical = df[df["created_at"] < recent_cutoff]

    # Daily review count per product (historical baseline)
    hist_daily = historical.groupby(
        [historical["created_at"].dt.date, "product_name"]
    ).size().reset_index(name="daily_count")

    # Baseline stats per product
    baseline = hist_daily.groupby("product_name").agg(
        mean_daily_volume=("daily_count", "mean"),
        std_daily_volume=("daily_count", "std")
    ).reset_index()
    baseline["std_daily_volume"] = baseline["std_daily_volume"].fillna(1)

    # Recent review count per product (total in window)
    recent_counts = recent.groupby("product_name").size().reset_index(
        name="recent_count"
    )
    # Convert to daily rate for fair comparison
    recent_counts["recent_daily_rate"] = recent_counts["recent_count"] / window_days

    # Merge and compute z-scores
    spike_df = recent_counts.merge(baseline, on="product_name", how="inner")
    spike_df["volume_zscore"] = (
        (spike_df["recent_daily_rate"] - spike_df["mean_daily_volume"])
        / spike_df["std_daily_volume"].clip(lower=0.1)
    )

    # Flag spikes
    spike_df["is_volume_spike"] = spike_df["volume_zscore"] >= zscore_threshold
    spikes = spike_df[spike_df["is_volume_spike"]].sort_values(
        "volume_zscore", ascending=False
    )

    logger.info(f"Volume spike detection: {len(spikes)} products with spikes detected")

    return spikes


def generate_alert_report(
    df: pd.DataFrame,
    product_stats: pd.DataFrame,
    volume_spikes: pd.DataFrame,
    config: dict
) -> pd.DataFrame:
    """
    Generate a consolidated alert report combining all flag types.

    This is the output that would go to a:
    - Slack channel for brand managers
    - Looker dashboard for brand health monitoring
    - Weekly automated email digest

    Each alert row contains:
    - product_name: Which product
    - alert_type: What kind of issue
    - severity: High / Medium / Low
    - evidence: Specific details (keywords found, scores, etc.)
    - review_count: How many reviews evidence is based on
    - recommendation: Suggested action
    """
    quality_cfg = config["quality_flags"]
    alerts = []

    # ── Alert Type 1: High Negative Sentiment Rate ─────────────────────────
    if not product_stats.empty:
        high_neg = product_stats[
            (product_stats["negative_rate"] > quality_cfg["negative_sentiment_threshold"]) &
            (product_stats["review_count"] >= 10)  # Minimum reviews for reliability
        ]

        for _, row in high_neg.iterrows():
            severity = "HIGH" if row["neg_rate_zscore"] > 3 else "MEDIUM"
            alerts.append({
                "alert_type": "High Negative Sentiment",
                "product_name": row["product_name"],
                "brand_name": row.get("brand_name", "Unknown"),
                "severity": severity,
                "evidence": f"{row['negative_rate']*100:.0f}% negative reviews "
                            f"(z-score: {row['neg_rate_zscore']:.1f})",
                "review_count": row["review_count"],
                "recommendation": "Review recent negative reviews. Consider whether "
                                  "formula/packaging changes are needed."
            })

    # ── Alert Type 2: Volume Spikes ────────────────────────────────────────
    if not volume_spikes.empty:
        for _, row in volume_spikes.head(10).iterrows():
            alerts.append({
                "alert_type": "Review Volume Spike",
                "product_name": row["product_name"],
                "brand_name": "Unknown",
                "severity": "MEDIUM",
                "evidence": f"Recent daily rate: {row['recent_daily_rate']:.1f} reviews/day "
                            f"(baseline: {row['mean_daily_volume']:.1f}, z-score: {row['volume_zscore']:.1f})",
                "review_count": row["recent_count"],
                "recommendation": "Investigate cause of spike — check social media "
                                  "for viral posts or influencer mentions."
            })

    # ── Alert Type 3: Keyword-Flagged Products ─────────────────────────────
    if "has_quality_flag" in df.columns and "product_name" in df.columns:
        flagged_reviews = df[df["has_quality_flag"] & df["product_name"].notna()]

        if not flagged_reviews.empty:
            flagged_products = flagged_reviews.groupby("product_name").agg(
                flag_count=("has_quality_flag", "sum"),
                keywords=("quality_keywords_found", lambda x: list(
                    set([kw for sublist in x.dropna() for kw in (sublist if isinstance(sublist, list) else [])])
                )),
                brand_name=("brand_name", "first") if "brand_name" in flagged_reviews.columns else ("flag_count", "first")
            ).reset_index()

            # Only alert on products with multiple flagged reviews
            flagged_products = flagged_products[flagged_products["flag_count"] >= 3]

            for _, row in flagged_products.head(10).iterrows():
                alerts.append({
                    "alert_type": "Quality Keywords Detected",
                    "product_name": row["product_name"],
                    "brand_name": row.get("brand_name", "Unknown"),
                    "severity": "HIGH" if row["flag_count"] >= 10 else "MEDIUM",
                    "evidence": f"{row['flag_count']} reviews mention: {row['keywords']}",
                    "review_count": row["flag_count"],
                    "recommendation": "Escalate to product/quality team for investigation."
                })

    if not alerts:
        logger.info("No alerts generated — brand health looks good!")
        return pd.DataFrame()

    alert_df = pd.DataFrame(alerts)
    alert_df["generated_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    alert_df = alert_df.sort_values(
        ["severity", "review_count"],
        ascending=[True, False]  # HIGH severity first, then by volume
    )

    logger.info(f"Generated {len(alert_df)} alerts: "
                f"{(alert_df['severity']=='HIGH').sum()} HIGH, "
                f"{(alert_df['severity']=='MEDIUM').sum()} MEDIUM")

    return alert_df


def run_quality_flagging(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Main function: run all quality checks and generate alert report."""
    config = load_config(config_path)
    processed_dir = Path(config["data"]["processed_dir"])

    # Load data with sentiment
    input_path = processed_dir / "reviews_with_sentiment.csv"
    if not input_path.exists():
        input_path = processed_dir / config["data"]["combined_output_file"]

    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df):,} reviews for quality analysis")

    # Run all checks
    quality_keywords = config["quality_flags"]["quality_keywords"]
    df = flag_keyword_issues(df, quality_keywords)
    product_stats = compute_product_sentiment_stats(df)
    volume_spikes = detect_volume_spikes(
        df,
        zscore_threshold=config["quality_flags"]["volume_spike_zscore"]
    )

    # Generate alert report
    alert_df = generate_alert_report(df, product_stats, volume_spikes, config)

    # Save outputs
    if not product_stats.empty:
        product_stats.to_csv(processed_dir / "product_sentiment_stats.csv", index=False)
    if not alert_df.empty:
        alert_df.to_csv(processed_dir / "quality_alerts.csv", index=False)

    logger.info(f"✅ Quality flagging complete.")
    return alert_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    alerts = run_quality_flagging()
    print("\n=== QUALITY ALERTS ===")
    if not alerts.empty:
        print(alerts[["severity", "alert_type", "product_name", "evidence"]].to_string())
    else:
        print("No alerts — all products look healthy!")
