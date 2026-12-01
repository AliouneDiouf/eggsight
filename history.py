"""History of batch analyses, stored in SQLite."""

import re
import sqlite3
from datetime import datetime

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch TEXT NOT NULL,
    batch_date TEXT NOT NULL,     -- date in the folder name, else the analysis date
    analyzed_at TEXT NOT NULL,
    images INTEGER NOT NULL,
    alive INTEGER NOT NULL,
    dead INTEGER NOT NULL,
    viability REAL,               -- alive / (alive + dead), in %
    flagged_images INTEGER NOT NULL,
    corrected_images INTEGER NOT NULL,
    reviewer_note TEXT
)
"""

# Latest analysis of each batch
LATEST = """
SELECT * FROM analyses a
WHERE id = (SELECT MAX(id) FROM analyses b WHERE b.batch = a.batch)
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def batch_date(batch: str) -> str:
    match = re.search(r"\d{4}-\d{2}-\d{2}", batch)
    return match.group(0) if match else datetime.now().date().isoformat()


def save(stats: dict) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO analyses (batch, batch_date, analyzed_at, images, alive, dead, viability,"
            " flagged_images, corrected_images, reviewer_note) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                stats["batch"], batch_date(stats["batch"]), datetime.now().isoformat(timespec="seconds"),
                stats["images"], stats["alive"], stats["dead"], stats["viability"],
                stats["flagged_images"], stats["corrected_images"], stats.get("reviewer_note", ""),
            ),
        )


def previous(batch: str) -> dict | None:
    """Latest analysis of the batch that comes just before this one."""
    with connect() as conn:
        row = conn.execute(
            f"SELECT * FROM ({LATEST}) WHERE batch != ? AND batch_date <= ? "
            "ORDER BY batch_date DESC, id DESC LIMIT 1",
            (batch, batch_date(batch)),
        ).fetchone()
    return dict(row) if row else None


def latest(batch: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(f"SELECT * FROM ({LATEST}) WHERE batch = ?", (batch,)).fetchone()
    return dict(row) if row else None


def list_latest(month: str | None = None, order: str = "date") -> list[dict]:
    """Latest analysis of each batch, optionally for one month (YYYY-MM)."""
    order_by = "viability ASC" if order == "viability" else "batch_date DESC"
    query = f"SELECT * FROM ({LATEST})"
    params = ()
    if month:
        query += " WHERE batch_date LIKE ?"
        params = (f"{month}%",)
    with connect() as conn:
        return [dict(r) for r in conn.execute(f"{query} ORDER BY {order_by}", params)]
