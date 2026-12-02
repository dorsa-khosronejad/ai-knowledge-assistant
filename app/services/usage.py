"""Usage and feedback tracking in SQLite (one file, no extra services)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    found INTEGER NOT NULL,
    top_score REAL NOT NULL,
    latency_ms INTEGER NOT NULL,
    sources TEXT NOT NULL,
    rating INTEGER,
    comment TEXT
)
"""


def _connect() -> sqlite3.Connection:
    path = settings.usage_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def log_query(
    question: str,
    answer: str,
    found: bool,
    top_score: float,
    latency_ms: int,
    sources: List[Dict[str, Any]],
) -> int:
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO queries (created_at, question, answer, found, top_score, latency_ms, sources)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (created, question, answer, int(found), top_score, latency_ms, json.dumps(sources)),
        )
        return int(cur.lastrowid)


def set_feedback(query_id: int, rating: int, comment: Optional[str] = None) -> bool:
    """Store a thumbs up (1) or down (-1). Returns False if the query does not exist."""
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "UPDATE queries SET rating = ?, comment = ? WHERE id = ?",
            (rating, comment, query_id),
        )
        return cur.rowcount > 0


def stats(days: int = 14) -> Dict[str, Any]:
    today = datetime.now(timezone.utc).date()
    first_day = today - timedelta(days=days - 1)

    with closing(_connect()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
        row = conn.execute(
            "SELECT SUM(found), AVG(latency_ms), COUNT(rating),"
            " SUM(rating = 1), SUM(rating = -1) FROM queries"
        ).fetchone()
        per_day_rows = conn.execute(
            "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n FROM queries"
            " WHERE substr(created_at, 1, 10) >= ? GROUP BY day",
            (first_day.isoformat(),),
        ).fetchall()
        downvoted = conn.execute(
            "SELECT id, created_at, question, answer FROM queries"
            " WHERE rating = -1 ORDER BY id DESC LIMIT 10"
        ).fetchall()

    answered = int(row[0] or 0)
    rated = int(row[2] or 0)
    up = int(row[3] or 0)
    down = int(row[4] or 0)
    counts = {r["day"]: r["n"] for r in per_day_rows}
    per_day = []
    for offset in range(days):
        day = (first_day + timedelta(days=offset)).isoformat()
        per_day.append({"day": day, "count": counts.get(day, 0)})

    return {
        "total_queries": total,
        "answered": answered,
        "refused": total - answered,
        "refusal_rate": (total - answered) / total if total else 0.0,
        "avg_latency_ms": round(row[1]) if row[1] is not None else 0,
        "rated": rated,
        "thumbs_up": up,
        "thumbs_down": down,
        "satisfaction": (up / rated) if rated else None,
        "per_day": per_day,
        "downvoted": [dict(r) for r in downvoted],
    }
