"""Fetch recent Reddit posts and comments as raw complaint-like text."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import praw
from dotenv import load_dotenv

load_dotenv()

SUBREDDITS = [
    "startups",
    "entrepreneur",
    "SaaS",
    "productivity",
    "programming",
    "technology",
]

MAX_POSTS = 500
DAYS_WINDOW = 90
MIN_TEXT_LEN = 40
MAX_COMMENTS_PER_POST = 3
# Cap total strings so Groq extraction stays practical for local MVP
MAX_RAW_TEXTS = 600


def _reddit_client() -> praw.Reddit:
    client_id = os.environ.get("REDDIT_CLIENT_ID", "").strip()
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
    user_agent = os.environ.get("REDDIT_USER_AGENT", "PainPointScanner/0.1").strip()
    if not client_id or not client_secret:
        raise ValueError("REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET must be set in the environment.")
    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def _utc_cutoff_ts() -> float:
    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS_WINDOW)
    return cutoff.timestamp()


def _post_body(submission: praw.models.Submission) -> str:
    title = (submission.title or "").strip()
    selftext = (submission.selftext or "").strip()
    if selftext and selftext not in ("[removed]", "[deleted]"):
        return f"{title}\n{selftext}".strip()
    return title


def _comment_text(comment: praw.models.Comment) -> str | None:
    body = (getattr(comment, "body", None) or "").strip()
    if not body or body in ("[removed]", "[deleted]"):
        return None
    if len(body) < MIN_TEXT_LEN:
        return None
    return body


def scrape_complaints() -> list[str]:
    """
    Collect submissions from the last DAYS_WINDOW days (up to MAX_POSTS posts),
    plus top-level comments, as separate complaint texts (capped at MAX_RAW_TEXTS).
    """
    reddit = _reddit_client()
    cutoff_ts = _utc_cutoff_ts()
    out: list[str] = []
    seen: set[int] = set()

    def add_text(text: str) -> bool:
        t = text.strip()
        if len(t) < MIN_TEXT_LEN:
            return False
        h = hash(t)
        if h in seen:
            return False
        seen.add(h)
        out.append(t)
        return True

    posts_seen = 0
    per_sub_limit = max(120, MAX_POSTS // len(SUBREDDITS) + 40)

    for sub_name in SUBREDDITS:
        if posts_seen >= MAX_POSTS or len(out) >= MAX_RAW_TEXTS:
            break
        subreddit = reddit.subreddit(sub_name)
        try:
            for submission in subreddit.new(limit=per_sub_limit):
                if posts_seen >= MAX_POSTS or len(out) >= MAX_RAW_TEXTS:
                    break
                if submission.created_utc < cutoff_ts:
                    break
                posts_seen += 1
                add_text(_post_body(submission))
                if len(out) >= MAX_RAW_TEXTS:
                    break
                try:
                    submission.comments.replace_more(limit=0)
                    comments = submission.comments.list()[:MAX_COMMENTS_PER_POST]
                    for c in comments:
                        if len(out) >= MAX_RAW_TEXTS:
                            break
                        ct = _comment_text(c)
                        if ct:
                            add_text(ct)
                except Exception:
                    continue
        except Exception:
            continue

    return out
