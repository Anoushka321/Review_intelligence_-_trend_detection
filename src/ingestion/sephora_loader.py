"""
sephora_loader.py
=================
Loads and validates the Sephora Products & Skincare Reviews dataset from Kaggle.

DATASET DETAILS:
----------------
Source: https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews
Size: ~1 million reviews | ~8,000 products
Scraped from: Sephora.com (publicly available review data)

WHY THIS DATASET:
-----------------
Charlotte Tilbury is sold on Sephora. This dataset contains real customer reviews
of makeup and skincare products — including many Charlotte Tilbury products and
direct competitors (NARS, MAC, Fenty, etc.).

This gives us a large labelled dataset (star ratings = proxy for sentiment)
that we can use to:
1. Validate our HuggingFace sentiment model
2. Build brand benchmarking comparisons
3. Identify which product categories drive negative reviews

DOWNLOAD INSTRUCTIONS:
----------------------
1. Create a free Kaggle account: https://www.kaggle.com
2. Go to your Kaggle profile → Settings → API → Create Token
   This downloads kaggle.json — put it in ~/.kaggle/kaggle.json
3. Run:
   pip install kaggle
   kaggle datasets download -d nadyinky/sephora-products-and-skincare-reviews -p data/raw/
   unzip data/raw/sephora-products-and-skincare-reviews.zip -d data/raw/
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_sephora_reviews(config: dict, sample_size: int = 200_000) -> pd.DataFrame:
    """
    Load the Sephora reviews CSV and standardise column names to match our pipeline.

    The Kaggle dataset comes in multiple chunks (reviews_0-250.csv, reviews_250-500.csv, etc.)
    We load the first chunk by default. Pass sample_size=None to load all.

    KEY COLUMNS WE USE:
    - review_text: The actual review content (this is what NLP runs on)
    - rating: 1-5 star rating (ground truth for sentiment validation)
    - product_name: What product is being reviewed
    - brand_name: The brand (lets us group by Charlotte Tilbury vs competitors)
    - skin_type: Reviewer's skin type (useful for segmentation)
    - is_recommended: Boolean (additional sentiment signal)
    - helpfulness: How many people found the review helpful (quality signal)
    """
    raw_dir = Path(config["data"]["raw_dir"])

    # Load reviews
    reviews_file = raw_dir / config["data"]["sephora_reviews_file"]

    if not reviews_file.exists():
        raise FileNotFoundError(
            f"Sephora reviews file not found at {reviews_file}\n"
            "Please download it using:\n"
            "  kaggle datasets download -d nadyinky/sephora-products-and-skincare-reviews -p data/raw/\n"
            "  unzip data/raw/sephora-products-and-skincare-reviews.zip -d data/raw/"
        )

    logger.info(f"Loading Sephora reviews from {reviews_file}...")
    df_reviews = pd.read_csv(reviews_file, nrows=sample_size)
    logger.info(f"Loaded {len(df_reviews):,} reviews")

    return df_reviews


def load_sephora_products(config: dict) -> pd.DataFrame:
    """
    Load the Sephora product metadata (prices, categories, ingredients).

    This lets us JOIN reviews with product info to answer questions like:
    "Do expensive products get better reviews?"
    "Which product category has the most complaints?"
    """
    raw_dir = Path(config["data"]["raw_dir"])
    products_file = raw_dir / config["data"]["sephora_products_file"]

    if not products_file.exists():
        logger.warning(f"Products file not found at {products_file}. Skipping product join.")
        return pd.DataFrame()

    logger.info(f"Loading Sephora product info from {products_file}...")
    df_products = pd.read_csv(products_file)
    logger.info(f"Loaded {len(df_products):,} products")

    return df_products


def standardise_sephora_data(
    df_reviews: pd.DataFrame,
    df_products: pd.DataFrame
) -> pd.DataFrame:
    """
    Standardise Sephora data to match the same schema as Reddit data.

    Both data sources will be combined into one DataFrame for unified analysis.
    We need consistent column names across both sources.

    STANDARDISED SCHEMA:
    - source: Where the data came from ("sephora", "reddit", "reddit_comment")
    - review_text: The text to analyse
    - rating: 1-5 (Sephora has this; Reddit uses upvotes as a proxy)
    - brand_name: Brand
    - product_name: Product name
    - created_at: Date
    - sentiment_label: Derived from rating (1-2 = negative, 3 = neutral, 4-5 = positive)
                       This gives us GROUND TRUTH to validate our model against!
    """
    df = df_reviews.copy()

    # Rename columns to standard schema
    column_mapping = {
        "review_text": "review_text",           # keep as-is
        "rating": "rating",                      # 1-5 stars
        "product_name": "product_name",
        "brand_name": "brand_name",
        "skin_type": "skin_type",
        "is_recommended": "is_recommended",
        "helpfulness": "helpfulness",
        "review_title": "review_title",
        "submission_time": "created_at",
    }

    # Only keep columns that exist in the dataset
    existing_cols = {k: v for k, v in column_mapping.items() if k in df.columns}
    df = df.rename(columns=existing_cols)

    # Add source identifier
    df["source"] = "sephora"

    # Create ground-truth sentiment label from star rating
    # This is crucial: we'll use this to VALIDATE our ML model later
    def rating_to_sentiment(rating):
        if pd.isna(rating):
            return "neutral"
        rating = float(rating)
        if rating <= 2:
            return "negative"
        elif rating == 3:
            return "neutral"
        else:  # 4 or 5
            return "positive"

    df["ground_truth_sentiment"] = df["rating"].apply(rating_to_sentiment)

    # Clean up dates
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        df["created_at"] = df["created_at"].dt.strftime("%Y-%m-%d")

    # Merge with product info if available
    if not df_products.empty and "product_id" in df.columns:
        merge_cols = ["product_id", "primary_category", "secondary_category",
                      "price_usd", "loves_count"]
        merge_cols = [c for c in merge_cols if c in df_products.columns]

        if merge_cols:
            df = df.merge(
                df_products[merge_cols],
                on="product_id",
                how="left"
            )
            logger.info("Merged product metadata with reviews")

    # Keep only rows with actual review text
    df = df[df["review_text"].notna() & (df["review_text"].str.len() > 10)]

    # Select final columns
    keep_cols = [
        "source", "brand_name", "product_name", "review_text",
        "rating", "ground_truth_sentiment", "created_at",
        "skin_type", "is_recommended", "helpfulness"
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols]

    logger.info(f"Standardised Sephora data: {len(df):,} reviews")
    logger.info(f"Sentiment distribution:\n{df['ground_truth_sentiment'].value_counts()}")

    return df


def filter_charlotte_tilbury(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter for Charlotte Tilbury products specifically.
    Useful for focused analysis when applying to CT roles.
    """
    ct_mask = df["brand_name"].str.lower().str.contains(
        "charlotte tilbury", na=False
    )
    ct_df = df[ct_mask]
    logger.info(f"Found {len(ct_df)} Charlotte Tilbury reviews in Sephora dataset")
    return ct_df


def run_sephora_loading(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Main function: load, standardise, and save Sephora data."""
    config = load_config(config_path)

    # Load raw data
    df_reviews = load_sephora_reviews(config)
    df_products = load_sephora_products(config)

    # Standardise
    df = standardise_sephora_data(df_reviews, df_products)

    # Save processed version
    output_path = Path(config["data"]["processed_dir"]) / "sephora_standardised.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info(f"✅ Saved to {output_path}")
    return df


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    df = run_sephora_loading()
    print("\n=== Sephora Data Summary ===")
    print(f"Total reviews: {len(df):,}")
    print(f"\nTop brands:\n{df['brand_name'].value_counts().head(10)}")
    print(f"\nSentiment distribution:\n{df['ground_truth_sentiment'].value_counts()}")
    print(f"\nSample reviews:")
    print(df[["brand_name", "product_name", "review_text", "rating"]].head(3))
