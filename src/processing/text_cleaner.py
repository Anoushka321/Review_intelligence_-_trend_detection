"""
text_cleaner.py
===============
NLP pre-processing pipeline: cleans and normalises raw review text.

WHY CLEANING MATTERS:
---------------------
Raw text from Reddit/reviews contains noise that confuses ML models:
- "OMG I LOVE this product!!! 😍😍" → model can't process emojis well
- "www.charlottetilbury.com is amazing" → URL adds no sentiment info
- "buy it NOW!!! its incredible" → extra punctuation, lowercase needed

Cleaning steps bring text to a consistent format so:
1. HuggingFace tokeniser processes it correctly
2. BERTopic can cluster similar texts together
3. Keyword matching (for quality flags) works reliably

WHAT WE DO AND DON'T CLEAN:
----------------------------
✅ Remove URLs, HTML tags, excessive whitespace
✅ Remove Reddit-specific formatting (markdown, /u/username, /r/subreddit)
✅ Normalise punctuation (convert "!!!" to "!")
✅ Handle emojis (either remove or convert to text description)
❌ We do NOT remove stopwords for the transformer models (BERT uses them)
❌ We do NOT stem/lemmatize (BERT understands morphology)
❌ We do NOT lowercase everything (BERT uses casing as a signal)
"""

import re
import pandas as pd
import yaml
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Regex patterns (compiled once for performance) ─────────────────────────
# Compiling regex patterns outside functions means they're compiled once,
# not every time the function is called (important when processing 200k reviews)
URL_PATTERN = re.compile(
    r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
)
HTML_PATTERN = re.compile(r"<[^>]+>")
REDDIT_USER_PATTERN = re.compile(r"/u/\w+")
REDDIT_SUB_PATTERN = re.compile(r"/r/\w+")
MARKDOWN_PATTERN = re.compile(r"[*_~`#^|>]")
EXCESSIVE_PUNCT = re.compile(r"([!?.]){2,}")   # !!! → !
EXCESSIVE_WHITESPACE = re.compile(r"\s{2,}")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE
)


def clean_text(text: str, remove_emojis: bool = True) -> Optional[str]:
    """
    Clean a single review text string.

    Args:
        text: Raw review text
        remove_emojis: If True, remove emoji characters. If False, keep them
                       (some models can handle emojis as sentiment signals)

    Returns:
        Cleaned text string, or None if text is too short after cleaning
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return None

    # Step 1: Remove URLs (contain no sentiment information)
    text = URL_PATTERN.sub("", text)

    # Step 2: Remove HTML tags (from Sephora website scraping)
    text = HTML_PATTERN.sub("", text)

    # Step 3: Remove Reddit-specific patterns
    text = REDDIT_USER_PATTERN.sub("", text)  # /u/username
    text = REDDIT_SUB_PATTERN.sub("", text)   # /r/subreddit
    text = MARKDOWN_PATTERN.sub("", text)      # bold/italic/strikethrough

    # Step 4: Handle emojis
    if remove_emojis:
        text = EMOJI_PATTERN.sub(" ", text)

    # Step 5: Normalise punctuation
    # "I LOVE it!!!" → "I LOVE it!"
    text = EXCESSIVE_PUNCT.sub(r"\1", text)

    # Step 6: Normalise whitespace
    text = EXCESSIVE_WHITESPACE.sub(" ", text).strip()

    # Step 7: Filter out very short texts (not useful for NLP)
    if len(text.split()) < 3:
        return None

    return text


def extract_product_mentions(text: str, brand_keywords: dict) -> list:
    """
    Find which brands/products are mentioned in a review.

    This is called 'entity extraction' — we want to know
    "this review is about Charlotte Tilbury Foundation" not just
    "this is a positive review."

    Returns a list of matched keywords found in the text.
    """
    if not text:
        return []

    text_lower = text.lower()
    mentions = []

    all_keywords = (
        brand_keywords.get("primary", []) +
        brand_keywords.get("competitor", []) +
        brand_keywords.get("category", [])
    )

    for keyword in all_keywords:
        if keyword.lower() in text_lower:
            mentions.append(keyword.lower())

    return list(set(mentions))  # Deduplicate


def detect_quality_keywords(text: str, quality_keywords: list) -> list:
    """
    Check if a review mentions any quality-related issue keywords.

    This is a fast rule-based check BEFORE running the full ML pipeline.
    If "breakout" or "allergic reaction" appears in the text,
    we want to flag it immediately regardless of overall sentiment score.

    Returns a list of matched quality keywords.
    """
    if not text:
        return []

    text_lower = text.lower()
    return [kw for kw in quality_keywords if kw.lower() in text_lower]


def compute_text_features(text: str) -> dict:
    """
    Compute simple linguistic features from text.

    These features can be used:
    1. As additional signals in ML models
    2. To filter out low-quality reviews (too short, all caps = probably spam)
    3. For EDA to understand the data distribution

    Features computed:
    - word_count: How detailed the review is
    - avg_word_length: Longer words often indicate more technical/detailed reviews
    - exclamation_count: Enthusiasm signal
    - question_count: Uncertainty/concern signal
    - caps_ratio: HIGH CAPS might indicate strong emotion (anger or excitement)
    - has_skin_type_mention: Did they mention their skin type? (context signal)
    """
    if not text:
        return {}

    words = text.split()
    skin_type_words = ["oily", "dry", "combination", "sensitive", "normal", "mature", "acne"]

    return {
        "word_count": len(words),
        "char_count": len(text),
        "avg_word_length": sum(len(w) for w in words) / max(len(words), 1),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "caps_ratio": sum(1 for c in text if c.isupper()) / max(len(text), 1),
        "has_skin_mention": int(any(s in text.lower() for s in skin_type_words)),
    }


def process_dataframe(
    df: pd.DataFrame,
    config: dict,
    text_col: str = "review_text"
) -> pd.DataFrame:
    """
    Apply the full cleaning pipeline to a DataFrame of reviews.

    This is the main function you'll call in the notebooks.
    It:
    1. Cleans each review text
    2. Extracts product/brand mentions
    3. Flags quality keywords
    4. Computes text features
    5. Removes rows that are too short after cleaning

    Progress is logged so you can see it working on large datasets.
    """
    logger.info(f"Processing {len(df):,} reviews...")

    brand_keywords = config.get("brand_keywords", {})
    quality_keywords = config.get("quality_flags", {}).get("quality_keywords", [])

    df = df.copy()

    # ── 1. Clean text ──────────────────────────────────────────
    logger.info("Cleaning text...")
    df["cleaned_text"] = df[text_col].apply(clean_text)

    # Remove rows where cleaning resulted in too-short text
    original_len = len(df)
    df = df[df["cleaned_text"].notna()].copy()
    logger.info(f"Removed {original_len - len(df):,} rows with insufficient text after cleaning")

    # ── 2. Extract product mentions ────────────────────────────
    logger.info("Extracting brand/product mentions...")
    df["product_mentions"] = df["cleaned_text"].apply(
        lambda t: extract_product_mentions(t, brand_keywords)
    )
    df["has_brand_mention"] = df["product_mentions"].apply(lambda x: len(x) > 0)

    # ── 3. Flag quality keywords ──────────────────────────────
    logger.info("Detecting quality keywords...")
    df["quality_keywords_found"] = df["cleaned_text"].apply(
        lambda t: detect_quality_keywords(t, quality_keywords)
    )
    df["has_quality_flag"] = df["quality_keywords_found"].apply(lambda x: len(x) > 0)

    # ── 4. Compute text features ──────────────────────────────
    logger.info("Computing text features...")
    feature_records = df["cleaned_text"].apply(compute_text_features)
    features_df = pd.DataFrame(feature_records.tolist(), index=df.index)
    df = pd.concat([df, features_df], axis=1)

    logger.info(f"✅ Processing complete. Final dataset: {len(df):,} reviews")
    logger.info(f"Reviews with quality flags: {df['has_quality_flag'].sum():,}")

    return df


def run_cleaning_pipeline(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Load all raw data sources, clean them, and combine into one unified DataFrame.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["data"]["raw_dir"])
    processed_dir = Path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = []

    # Load Reddit data (if it exists)
    reddit_path = raw_dir / config["data"]["reddit_output_file"]
    if reddit_path.exists():
        logger.info("Loading Reddit data...")
        df_reddit = pd.read_csv(reddit_path)
        df_reddit_clean = process_dataframe(df_reddit, config)
        all_dfs.append(df_reddit_clean)
        logger.info(f"Reddit: {len(df_reddit_clean):,} cleaned reviews")

    # Load Sephora data (if it exists)
    sephora_path = processed_dir / "sephora_standardised.csv"
    if sephora_path.exists():
        logger.info("Loading Sephora data...")
        df_sephora = pd.read_csv(sephora_path)
        df_sephora_clean = process_dataframe(df_sephora, config)
        all_dfs.append(df_sephora_clean)
        logger.info(f"Sephora: {len(df_sephora_clean):,} cleaned reviews")

    if not all_dfs:
        raise RuntimeError("No data found. Run ingestion scripts first.")

    # Combine all sources
    df_combined = pd.concat(all_dfs, ignore_index=True)
    df_combined = df_combined.drop_duplicates(subset=["cleaned_text"])

    # Save
    output_path = processed_dir / config["data"]["combined_output_file"]
    df_combined.to_csv(output_path, index=False)
    logger.info(f"✅ Combined dataset saved: {len(df_combined):,} reviews → {output_path}")

    return df_combined


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run_cleaning_pipeline()
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nSource distribution:\n{df['source'].value_counts()}")
    print(f"\nQuality flags: {df['has_quality_flag'].sum()} reviews flagged")
