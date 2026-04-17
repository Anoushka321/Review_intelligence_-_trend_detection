"""
topic_model.py
==============
Discovers latent topics in beauty reviews using BERTopic.

WHAT IS TOPIC MODELLING?
-------------------------
Topic modelling is unsupervised machine learning that finds groups of
related words/concepts in a text corpus — WITHOUT you telling it what
the topics are in advance.

Traditional topic models (LDA) used word frequency statistics.
BERTopic uses neural sentence embeddings, which means it understands
MEANING, not just word counts:
- "foundation" in "a good foundation shade" vs "a solid foundation of knowledge"
  → LDA treats these identically; BERTopic knows they're different contexts

HOW BERTOPIC WORKS (step by step):
-----------------------------------
1. EMBED: Convert each review to a dense vector (semantic embedding)
   using a sentence transformer model (all-MiniLM-L6-v2)
   → Reviews with similar meaning end up near each other in this vector space

2. REDUCE DIMENSIONS: Use UMAP to compress 384-dimension embeddings to 2D/5D
   → Preserves local structure while making clustering feasible

3. CLUSTER: Use HDBSCAN (density-based clustering) to find natural groups
   → Unlike k-means, HDBSCAN doesn't require you to specify number of clusters
   → Automatically labels "noise" points that don't fit any cluster

4. REPRESENT: Use c-TF-IDF to find the most distinctive words per cluster
   → These become the topic labels (e.g., "skin, breakout, reaction, redness")

WHY BERTOPIC IS GREAT FOR BUSINESS:
-------------------------------------
- No need to define topics in advance (discovers what consumers actually talk about)
- Produces interpretable keyword labels (non-technical stakeholders can understand)
- Can track HOW topics change over time (trend detection)
- Can find outlier topics (small but important signals)

WHAT TOPICS WE EXPECT TO FIND:
--------------------------------
Given beauty reviews, BERTopic will likely discover topics like:
- 🌟 Shade range / inclusivity discussions
- 💧 Hydration / dry skin performance
- 🤧 Skin reactions / breakout reports  ← Quality flags!
- 💰 Price / value for money
- 📦 Packaging / spillage issues
- ✨ Longevity / all-day wear
- 🔄 Repurchase / gift recommendations
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_topic_model(
    texts: list,
    config: dict,
    timestamps: Optional[list] = None
):
    """
    Train a BERTopic model on the review texts.

    Args:
        texts: List of cleaned review strings
        config: Configuration dict
        timestamps: Optional list of datetime objects (enables temporal analysis)

    Returns:
        Trained BERTopic model, topics array, probabilities array
    """
    try:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
        from umap import UMAP
        from hdbscan import HDBSCAN
    except ImportError:
        raise ImportError(
            "Run: pip install bertopic sentence-transformers umap-learn hdbscan"
        )

    topic_cfg = config["topic_model"]

    # ── Step 1: Sentence Embedding Model ──────────────────────────────────
    # all-MiniLM-L6-v2 is a good balance of speed and quality:
    # - 384-dimensional embeddings (small but expressive)
    # - ~20ms per sentence on CPU
    # - Open source, no API key needed
    logger.info(f"Loading embedding model: {topic_cfg['embedding_model']}")
    embedding_model = SentenceTransformer(topic_cfg["embedding_model"])

    # ── Step 2: Dimensionality Reduction ──────────────────────────────────
    # UMAP reduces 384 dims → 5 dims for clustering
    # Key parameters:
    # - n_neighbors: Controls how "local" vs "global" the structure is
    #   (lower = more local clusters, higher = preserves global structure)
    # - n_components: Target dimensions (5 is good for BERTopic)
    # - metric: "cosine" is best for text embeddings
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42  # For reproducibility
    )

    # ── Step 3: Clustering ─────────────────────────────────────────────────
    # HDBSCAN finds clusters of varying density
    # Key parameter: min_cluster_size (= min_topic_size in our config)
    # → Topics need at least this many reviews to be considered a real topic
    # → Smaller values = more (but noisier) topics
    # → Larger values = fewer (but more robust) topics
    hdbscan_model = HDBSCAN(
        min_cluster_size=topic_cfg["min_topic_size"],
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True  # Required for online inference later
    )

    # ── Step 4: BERTopic Assembly ─────────────────────────────────────────
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        top_n_words=topic_cfg["top_n_words"],
        language=topic_cfg["language"],
        calculate_probabilities=True,  # Gives confidence scores per topic
        verbose=True
    )

    logger.info(f"Training BERTopic on {len(texts):,} reviews...")
    logger.info("This may take 5-20 minutes depending on your hardware...")

    # Fit the model
    if timestamps is not None:
        # Training WITH timestamps enables temporal topic modelling
        # i.e., "how has this topic grown/shrunk over time?"
        topics, probs = topic_model.fit_transform(texts)
    else:
        topics, probs = topic_model.fit_transform(texts)

    n_topics = len(set(topics)) - 1  # -1 excludes the "outlier" topic (-1)
    logger.info(f"✅ Training complete! Discovered {n_topics} topics")

    return topic_model, topics, probs


def get_topic_summary(topic_model) -> pd.DataFrame:
    """
    Get a human-readable summary of all discovered topics.

    Returns a DataFrame with:
    - Topic ID
    - Representative keywords
    - Number of reviews assigned to this topic
    - Human-readable topic name (auto-generated from keywords)
    """
    topic_info = topic_model.get_topic_info()

    # Add keyword strings for each topic
    topic_summaries = []
    for _, row in topic_info.iterrows():
        topic_id = row["Topic"]
        if topic_id == -1:
            # Topic -1 is "outlier" — reviews that didn't fit any cluster
            keywords = "OUTLIERS (no clear topic)"
        else:
            # get_topic returns [(word, score), (word, score), ...]
            topic_words = topic_model.get_topic(topic_id)
            keywords = ", ".join([word for word, _ in topic_words[:8]])

        topic_summaries.append({
            "topic_id": topic_id,
            "num_reviews": row["Count"],
            "keywords": keywords,
            "topic_name": row.get("Name", f"Topic_{topic_id}")
        })

    df_topics = pd.DataFrame(topic_summaries)
    df_topics = df_topics.sort_values("num_reviews", ascending=False)

    return df_topics


def compute_topics_over_time(
    topic_model,
    texts: list,
    topics: list,
    timestamps: list,
    nr_bins: int = 12
) -> pd.DataFrame:
    """
    Compute how topic prominence changes over time.

    This is the "trend detection" part of the project!

    If Topic 5 (e.g., "allergic reaction, breakout, rash") has been
    growing over the past 3 months → that's a quality issue trend alert.

    If Topic 12 (e.g., "summer, glow, festival") appears only in summer months
    → that's seasonal trend data for marketing planning.

    Args:
        nr_bins: How many time periods to bin into (12 = roughly monthly for a year)

    Returns:
        DataFrame with topic frequency per time period
    """
    if timestamps is None or len(timestamps) == 0:
        logger.warning("No timestamps provided — skipping temporal analysis")
        return pd.DataFrame()

    logger.info("Computing topics over time...")

    topics_over_time = topic_model.topics_over_time(
        texts,
        timestamps,
        nr_bins=nr_bins,
        datetime_format="%Y-%m-%d"
    )

    return topics_over_time


def label_reviews_with_topics(
    df: pd.DataFrame,
    topics: list,
    probs: np.ndarray,
    topic_model
) -> pd.DataFrame:
    """
    Add topic assignments back to the original DataFrame.

    For each review, we add:
    - topic_id: The assigned topic number (-1 = outlier)
    - topic_probability: Confidence of the assignment
    - topic_keywords: The keyword summary of the assigned topic
    """
    df = df.copy()
    df["topic_id"] = topics
    df["topic_probability"] = probs.max(axis=1) if probs.ndim > 1 else probs

    # Get topic keyword summaries
    topic_keywords = {}
    for topic_id in set(topics):
        if topic_id == -1:
            topic_keywords[-1] = "outlier"
        else:
            words = topic_model.get_topic(topic_id)
            topic_keywords[topic_id] = ", ".join([w for w, _ in words[:5]])

    df["topic_keywords"] = df["topic_id"].map(topic_keywords)

    return df


def classify_topic_type(keywords: str) -> str:
    """
    Automatically classify topics into business-meaningful categories.

    This maps discovered topics to actionable business categories.
    In an interview, you'd present these to Charlotte Tilbury stakeholders
    as "here are the 5 types of conversations happening about your brand."
    """
    keywords_lower = keywords.lower() if keywords else ""

    quality_words = ["break", "rash", "reaction", "allergic", "burn", "itch",
                     "irritat", "peel", "clog", "expire"]
    packaging_words = ["leak", "spill", "broke", "crack", "pump", "packaging",
                       "container", "bottle"]
    shade_words = ["shade", "colour", "color", "match", "tone", "fair", "dark",
                   "medium", "range", "inclusive"]
    longevity_words = ["last", "wear", "fade", "crease", "stay", "transfer",
                       "all day", "hour"]
    value_words = ["price", "expensive", "worth", "value", "afford", "cheap",
                   "budget", "drugstore"]
    texture_words = ["texture", "feel", "dry", "oily", "smooth", "cakey",
                     "blend", "apply", "formula"]

    if any(w in keywords_lower for w in quality_words):
        return "🚨 Quality Issue"
    elif any(w in keywords_lower for w in packaging_words):
        return "📦 Packaging"
    elif any(w in keywords_lower for w in shade_words):
        return "🎨 Shade/Inclusivity"
    elif any(w in keywords_lower for w in longevity_words):
        return "⏱️ Longevity"
    elif any(w in keywords_lower for w in value_words):
        return "💰 Value/Price"
    elif any(w in keywords_lower for w in texture_words):
        return "✨ Texture/Formula"
    else:
        return "💬 General"


def run_topic_modelling(config_path: str = "configs/config.yaml") -> tuple:
    """Main function: train topic model and save all outputs."""
    config = load_config(config_path)
    processed_dir = Path(config["data"]["processed_dir"])

    # Load data with sentiment
    input_path = processed_dir / "reviews_with_sentiment.csv"
    if not input_path.exists():
        # Fall back to combined reviews
        input_path = processed_dir / config["data"]["combined_output_file"]

    if not input_path.exists():
        raise FileNotFoundError(f"Run previous pipeline steps first. Not found: {input_path}")

    logger.info(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df):,} reviews")

    # Get texts (minimum 10 words for meaningful topic assignment)
    mask = df["cleaned_text"].notna() & (df["word_count"] >= 10)
    df_filtered = df[mask].copy()
    texts = df_filtered["cleaned_text"].tolist()
    logger.info(f"Using {len(texts):,} reviews with 10+ words for topic modelling")

    # Get timestamps if available
    timestamps = None
    if "created_at" in df_filtered.columns:
        timestamps = pd.to_datetime(
            df_filtered["created_at"], errors="coerce"
        ).dt.strftime("%Y-%m-%d").tolist()

    # Train model
    topic_model, topics, probs = train_topic_model(texts, config, timestamps)

    # Get topic summary
    topic_summary = get_topic_summary(topic_model)
    topic_summary["topic_type"] = topic_summary["keywords"].apply(classify_topic_type)

    # Print topic summary
    logger.info("\n=== Discovered Topics ===")
    for _, row in topic_summary[topic_summary["topic_id"] != -1].head(15).iterrows():
        logger.info(f"Topic {row['topic_id']:3d} ({row['num_reviews']:5d} reviews) "
                    f"[{row['topic_type']}]: {row['keywords']}")

    # Label reviews with topics
    df_filtered = label_reviews_with_topics(df_filtered, topics, probs, topic_model)

    # Compute temporal trends
    if timestamps:
        topics_over_time = compute_topics_over_time(
            topic_model, texts, topics, timestamps
        )
        if not topics_over_time.empty:
            tot_path = processed_dir / "topics_over_time.csv"
            topics_over_time.to_csv(tot_path, index=False)
            logger.info(f"Saved temporal topic data to {tot_path}")

    # Save results
    topic_summary_path = processed_dir / "topic_summary.csv"
    topic_summary.to_csv(topic_summary_path, index=False)

    output_path = processed_dir / "reviews_with_topics.csv"
    df_filtered.to_csv(output_path, index=False)

    # Save model for reuse (push to HuggingFace Hub optionally)
    if config["topic_model"]["save_model"]:
        model_path = config["topic_model"]["model_save_path"]
        topic_model.save(model_path, serialization="safetensors", save_ctfidf=True)
        logger.info(f"✅ Model saved to {model_path}")

    logger.info(f"✅ Topic modelling complete. Results saved to {output_path}")

    return topic_model, df_filtered, topic_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    topic_model, df, topic_summary = run_topic_modelling()

    print("\n=== TOP 10 TOPICS ===")
    print(topic_summary[topic_summary["topic_id"] != -1].head(10)[
        ["topic_id", "num_reviews", "topic_type", "keywords"]
    ].to_string(index=False))
