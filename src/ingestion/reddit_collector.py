"""
reddit_collector.py
===================
Collects posts and comments from beauty subreddits using the Reddit PRAW API.

WHY WE USE REDDIT:
------------------
Reddit contains authentic, unfiltered consumer opinions. Unlike brand websites
(which curate reviews), Reddit users discuss products candidly — including
negative experiences, ingredient concerns, and comparisons to competitors.
This makes it a gold-mine for brand health monitoring.

HOW IT WORKS:
-------------
1. We authenticate with Reddit using PRAW (Python Reddit API Wrapper)
2. We fetch posts from several beauty subreddits
3. For each post, we optionally fetch top comments
4. We filter posts to those mentioning our target brands/products
5. We save everything to a CSV for downstream analysis

SETUP:
------
1. Go to https://www.reddit.com/prefs/apps
2. Click "Create App" → choose "script" type
3. Add http://localhost:8080 as redirect URI
4. Copy your client_id and client_secret into configs/config.yaml
"""

import praw
import pandas as pd
import yaml
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load the YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_reddit_client(config: dict) -> praw.Reddit:
    """
    Authenticate with Reddit API using credentials from config.

    PRAW handles OAuth2 authentication automatically.
    We use 'read_only=True' since we only need to read posts, not post/comment.
    """
    reddit_cfg = config["reddit"]
    reddit = praw.Reddit(
        client_id=reddit_cfg["client_id"],
        client_secret=reddit_cfg["client_secret"],
        user_agent=reddit_cfg["user_agent"],
        read_only=True  # We're only reading data, not posting
    )
    logger.info("Reddit client authenticated (read-only mode)")
    return reddit


def is_relevant_post(text: str, brand_keywords: dict) -> bool:
    """
    Check if a post mentions any of our target brands or product categories.

    We cast to lowercase for case-insensitive matching.
    A post is 'relevant' if it mentions either a primary brand OR a product category.
    """
    text_lower = text.lower()
    all_keywords = (
        brand_keywords.get("primary", []) +
        brand_keywords.get("competitor", []) +
        brand_keywords.get("category", [])
    )
    return any(kw.lower() in text_lower for kw in all_keywords)


def extract_post_data(post, config: dict) -> Optional[dict]:
    """
    Extract relevant fields from a PRAW submission (post) object.

    Reddit's API returns a 'Submission' object with many attributes.
    We extract only what's useful for our NLP pipeline.

    Key fields:
    - selftext: The body text of the post (what user wrote)
    - score: Net upvotes (quality signal — more upvotes = more community agreement)
    - num_comments: Engagement signal
    - created_utc: Unix timestamp → we convert to datetime
    """
    brand_keywords = config["brand_keywords"]

    # Combine title + body for relevance check
    full_text = f"{post.title} {post.selftext}"

    if not is_relevant_post(full_text, brand_keywords):
        return None  # Skip irrelevant posts

    return {
        "source": "reddit",
        "subreddit": str(post.subreddit),
        "post_id": post.id,
        "post_title": post.title,
        "review_text": post.selftext if post.selftext else post.title,
        "url": f"https://reddit.com{post.permalink}",
        "upvotes": post.score,
        "num_comments": post.num_comments,
        "created_at": datetime.utcfromtimestamp(post.created_utc).strftime("%Y-%m-%d"),
        "author": str(post.author) if post.author else "[deleted]",
        "flair": str(post.link_flair_text) if post.link_flair_text else None,
        "is_post": True
    }


def fetch_comments(post, max_comments: int = 20) -> list[dict]:
    """
    Fetch top-level comments from a Reddit post.

    WHY COMMENTS MATTER:
    Comments often contain the most specific product opinions.
    A post might say "What foundation do you recommend?" but comments
    say "Charlotte Tilbury Airbrush Flawless is incredible but pricey."

    We use 'replace_more(limit=0)' to remove the "load more comments"
    placeholders, then take only top-level comments (not nested replies)
    to avoid noise.
    """
    comments_data = []
    try:
        post.comments.replace_more(limit=0)  # Flatten comment tree
        for comment in list(post.comments)[:max_comments]:
            if comment.body and len(comment.body) > 20:  # Skip very short comments
                comments_data.append({
                    "source": "reddit_comment",
                    "subreddit": str(post.subreddit),
                    "post_id": post.id,
                    "post_title": post.title,
                    "review_text": comment.body,
                    "url": f"https://reddit.com{post.permalink}",
                    "upvotes": comment.score,
                    "num_comments": 0,
                    "created_at": datetime.utcfromtimestamp(comment.created_utc).strftime("%Y-%m-%d"),
                    "author": str(comment.author) if comment.author else "[deleted]",
                    "flair": None,
                    "is_post": False
                })
    except Exception as e:
        logger.warning(f"Could not fetch comments for post {post.id}: {e}")

    return comments_data


def collect_subreddit_data(
    reddit: praw.Reddit,
    subreddit_name: str,
    config: dict
) -> list[dict]:
    """
    Collect posts (and optionally comments) from a single subreddit.

    We support multiple sort methods:
    - 'hot': Currently trending posts (good for real-time monitoring)
    - 'new': Latest posts (good for catching issues early)
    - 'top': Best posts over a time period (good for understanding overall sentiment)
    """
    reddit_cfg = config["reddit"]
    sort_by = reddit_cfg.get("sort_by", "hot")
    limit = reddit_cfg.get("posts_per_subreddit", 500)
    fetch_comments_flag = reddit_cfg.get("fetch_comments", True)
    max_comments = reddit_cfg.get("max_comments_per_post", 20)

    subreddit = reddit.subreddit(subreddit_name)
    all_data = []

    logger.info(f"Fetching {limit} '{sort_by}' posts from r/{subreddit_name}...")

    # Get posts using the selected sorting method
    if sort_by == "hot":
        posts = subreddit.hot(limit=limit)
    elif sort_by == "new":
        posts = subreddit.new(limit=limit)
    elif sort_by == "top":
        time_filter = reddit_cfg.get("time_filter", "month")
        posts = subreddit.top(time_filter=time_filter, limit=limit)
    elif sort_by == "rising":
        posts = subreddit.rising(limit=limit)
    else:
        posts = subreddit.hot(limit=limit)

    # Process each post
    relevant_posts = 0
    for post in posts:
        post_data = extract_post_data(post, config)
        if post_data:
            all_data.append(post_data)
            relevant_posts += 1

            if fetch_comments_flag:
                comments = fetch_comments(post, max_comments)
                all_data.extend(comments)

        # Respectful rate limiting (Reddit allows 60 req/min)
        # PRAW handles this automatically but we add a small sleep for safety
        time.sleep(0.1)

    logger.info(f"r/{subreddit_name}: {relevant_posts} relevant posts collected")
    return all_data


def run_collection(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Main function: collect data from all configured subreddits.

    This is the entry point. It:
    1. Loads config
    2. Creates Reddit client
    3. Loops through subreddits
    4. Saves results to CSV
    """
    config = load_config(config_path)
    reddit = create_reddit_client(config)

    all_reviews = []
    subreddits = config["reddit"]["subreddits"]

    for subreddit_name in subreddits:
        try:
            data = collect_subreddit_data(reddit, subreddit_name, config)
            all_reviews.extend(data)
            logger.info(f"Total collected so far: {len(all_reviews)} items")
        except Exception as e:
            logger.error(f"Failed to collect from r/{subreddit_name}: {e}")
            continue

    # Convert to DataFrame
    df = pd.DataFrame(all_reviews)

    if df.empty:
        logger.warning("No data collected. Check your credentials and keywords.")
        return df

    # Remove duplicate posts/comments
    df = df.drop_duplicates(subset=["review_text"])

    # Save to CSV
    output_path = Path(config["data"]["raw_dir"]) / config["data"]["reddit_output_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    logger.info(f"✅ Saved {len(df)} records to {output_path}")
    logger.info(f"Date range: {df['created_at'].min()} to {df['created_at'].max()}")

    return df


if __name__ == "__main__":
    df = run_collection()
    print(df.head())
    print(f"\nTotal records: {len(df)}")
    print(f"Sources: {df['source'].value_counts().to_dict()}")
    print(f"Subreddits: {df['subreddit'].value_counts().to_dict()}")
