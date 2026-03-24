"""Embed pain points and cluster with AgglomerativeClustering."""

from __future__ import annotations

import os

# Avoid tokenizer deadlocks on Windows when the HF tokenizer uses fork/spawn.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

EMBED_MODEL = "all-MiniLM-L6-v2"

_model_singleton: SentenceTransformer | None = None


def _model() -> SentenceTransformer:
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = SentenceTransformer(EMBED_MODEL)
    return _model_singleton


def cluster_pain_points(
    pain_points: list[str],
) -> tuple[list[int], np.ndarray]:
    """
    Returns (label_per_row, embeddings) for each pain point string.
    """
    if not pain_points:
        return [], np.array([])
    model = _model()
    embeddings = model.encode(pain_points, show_progress_bar=False)
    n = len(pain_points)
    if n == 1:
        return [0], embeddings
    n_clusters = max(2, min(25, max(3, n // 4)))
    n_clusters = min(n_clusters, n)
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(embeddings)
    return labels.tolist(), embeddings


def representative_title(
    indices: list[int],
    pain_points: list[str],
    embeddings: np.ndarray,
) -> str:
    """Pick the pain point closest to the cluster centroid as the title."""
    if not indices:
        return "Misc"
    sub = embeddings[indices]
    centroid = sub.mean(axis=0)
    norms = np.linalg.norm(sub - centroid, axis=1)
    best_local = int(np.argmin(norms))
    return pain_points[indices[best_local]]


def build_cluster_records(
    raw_texts: list[str],
    extracted_pain_points: list[str],
    labels: list[int],
    embeddings: np.ndarray,
) -> list[dict]:
    """
    One record per sklearn cluster, sorted by frequency descending.
    Each dict has: sklearn_label, cluster_name, frequency, example_complaints.
    """
    if len(raw_texts) != len(extracted_pain_points) or len(labels) != len(extracted_pain_points):
        raise ValueError("raw_texts, extracted_pain_points, and labels must align")
    if not extracted_pain_points:
        return []

    by_label: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(int(lab), []).append(i)

    records: list[dict] = []
    for lab, idxs in by_label.items():
        title = representative_title(idxs, extracted_pain_points, embeddings)
        examples: list[str] = []
        for j in idxs:
            if raw_texts[j] not in examples:
                examples.append(raw_texts[j])
            if len(examples) >= 3:
                break
        while len(examples) < 3 and idxs:
            before = len(examples)
            for j in idxs:
                if len(examples) >= 3:
                    break
                t = raw_texts[j][:500]
                if t not in examples:
                    examples.append(t)
            if len(examples) == before:
                break
        records.append(
            {
                "sklearn_label": lab,
                "cluster_name": title[:200],
                "frequency": len(idxs),
                "example_complaints": examples[:3],
            }
        )

    records.sort(key=lambda r: r["frequency"], reverse=True)
    return records
