"""
SQLite-based storage for group chat rooms and messages.
"""

import sqlite3
from datetime import datetime
from contextlib import contextmanager

DB_PATH = "chat_history.db"


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS rooms (
                room_id TEXT PRIMARY KEY,
                room_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_id TEXT NOT NULL,
                sender TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                audio_path TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def create_room(room_id: str, room_name: str):
    with get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO rooms (room_id, room_name, created_at) VALUES (?, ?, ?)",
            (room_id, room_name, datetime.utcnow().isoformat()),
        )
        conn.commit()


def list_rooms():
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM rooms ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]


def add_message(room_id: str, sender: str, role: str, content: str, audio_path: str = None):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (room_id, sender, role, content, audio_path, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (room_id, sender, role, content, audio_path, datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_messages(room_id: str, limit: int = 50):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE room_id = ? ORDER BY id ASC LIMIT ?",
            (room_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]