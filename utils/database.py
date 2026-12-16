"""Sauvegarde des conversations et des statistiques dans SQLite."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List, Optional

import config


@contextmanager
def _conn():
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with _conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER REFERENCES conversations(id) ON DELETE CASCADE,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                duration_s REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def create_conversation(title: str, model: str) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO conversations (title, model, created_at) VALUES (?, ?, ?)",
            (title[:60], model, _now()),
        )
        return cur.lastrowid


def add_message(conv_id: int, role: str, content: str) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conv_id, role, content, _now()),
        )


def add_usage(conv_id: int, model: str, prompt_tokens: int, completion_tokens: int,
              duration_s: float) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO usage (conversation_id, model, prompt_tokens, completion_tokens, "
            "duration_s, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (conv_id, model, prompt_tokens, completion_tokens, duration_s, _now()),
        )


def list_conversations() -> List[Dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, title, model, created_at FROM conversations ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def load_messages(conv_id: int) -> List[Dict[str, str]]:
    with _conn() as c:
        rows = c.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conv_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conv_id: int) -> Optional[Dict]:
    with _conn() as c:
        row = c.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    return dict(row) if row else None


def delete_conversation(conv_id: int) -> None:
    with _conn() as c:
        c.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def get_stats() -> Dict:
    """Statistiques globales d'utilisation."""
    with _conn() as c:
        conv = c.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        msgs = c.execute("SELECT COUNT(*) FROM messages WHERE role = 'user'").fetchone()[0]
        tot = c.execute(
            "SELECT COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), "
            "COALESCE(SUM(duration_s),0) FROM usage"
        ).fetchone()
        per_model = c.execute(
            "SELECT model, COUNT(*) AS requetes, SUM(completion_tokens) AS tokens "
            "FROM usage GROUP BY model ORDER BY requetes DESC"
        ).fetchall()
    prompt_t, comp_t, dur = tot
    return {
        "conversations": conv,
        "questions": msgs,
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "tokens_per_s": round(comp_t / dur, 1) if dur else 0.0,
        "per_model": [dict(r) for r in per_model],
    }
