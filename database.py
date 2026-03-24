"""SQLite persistence for pain points and clusters."""

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "painpoints.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS clusters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cluster_name TEXT NOT NULL,
                frequency INTEGER NOT NULL,
                example_complaints TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pain_points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text TEXT NOT NULL,
                extracted_pain_point TEXT NOT NULL,
                cluster_id INTEGER,
                FOREIGN KEY (cluster_id) REFERENCES clusters(id)
            );

            CREATE INDEX IF NOT EXISTS idx_pain_points_cluster
            ON pain_points(cluster_id);
            """
        )
        conn.commit()
    finally:
        conn.close()


def clear_all() -> None:
    conn = get_connection()
    try:
        conn.execute("DELETE FROM pain_points")
        conn.execute("DELETE FROM clusters")
        conn.commit()
    finally:
        conn.close()


def insert_cluster(cluster_name: str, frequency: int, example_complaints: list[str]) -> int:
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO clusters (cluster_name, frequency, example_complaints)
            VALUES (?, ?, ?)
            """,
            (cluster_name, frequency, json.dumps(example_complaints)),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def insert_pain_point(raw_text: str, extracted_pain_point: str, cluster_id: int | None) -> None:
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO pain_points (raw_text, extracted_pain_point, cluster_id)
            VALUES (?, ?, ?)
            """,
            (raw_text, extracted_pain_point, cluster_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_clusters_for_dashboard() -> list[dict[str, Any]]:
    """Top clusters by frequency, with parsed example complaints."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT cluster_name, frequency, example_complaints
            FROM clusters
            ORDER BY frequency DESC
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            examples = json.loads(row["example_complaints"])
            out.append(
                {
                    "cluster_name": row["cluster_name"],
                    "frequency": row["frequency"],
                    "example_complaints": examples,
                }
            )
        return out
    finally:
        conn.close()
