"""Extract core pain points from raw text using Groq."""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_MODEL = "llama-3.1-8b-instant"
REQUEST_PAUSE_SEC = 0.05


def _client() -> Groq:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError("GROQ_API_KEY must be set in the environment.")
    return Groq(api_key=key)


def extract_pain_points(raw_complaints: list[str]) -> list[str]:
    """
    For each raw complaint, return one short sentence describing the core pain point.
    Order matches input; empty strings are skipped in output alignment by index.
    """
    if not raw_complaints:
        return []
    client = _client()
    results: list[str] = []
    system = (
        "You are analyzing user complaints from Reddit. "
        "Extract the core pain point from the text in one short sentence. "
        "Be specific and neutral. No quotes or prefixes—only the sentence."
    )
    for i, text in enumerate(raw_complaints):
        user = f"Complaint:\n{text[:8000]}"
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
                max_tokens=120,
            )
            out = (resp.choices[0].message.content or "").strip()
            out = out.split("\n")[0].strip().strip('"').strip("'")
            if not out:
                out = text[:200]
            results.append(out)
        except Exception:
            results.append(text[:200])
        if i < len(raw_complaints) - 1:
            time.sleep(REQUEST_PAUSE_SEC)
    return results
