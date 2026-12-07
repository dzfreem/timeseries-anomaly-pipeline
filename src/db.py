import sqlite3
from pathlib import Path
from typing import Iterable, Tuple

def get_connection(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(conn: sqlite3.Connection) -> None:
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                series_id TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                value REAL NOT NULL,
                unit TEXT,
                ingested_at_utc TEXT NOT NULL,
                UNIQUE(series_id, timestamp_utc)
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_observations_series_ts
            ON observations (series_id, timestamp_utc)
            """
        )

def upsert_observations(
        conn: sqlite3.Connection,
        rows: Iterable[Tuple[str, str, float, str | None, str]],
) -> int:
    """Insert observations; ignore exact duplicate (series_id, timestamp_utc) keys."""
    sql = """
        INSERT OR IGNORE INTO observations
            (series_id, timestamp_utc, value, unit, ingested_at_utc)
        VALUES (?, ?, ?, ?, ?)
    """
    with conn:
        cursor = conn.executemany(sql, list(rows))
    return cursor.rowcount