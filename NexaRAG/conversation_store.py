"""
NexaRAG Conversation Store

Stores conversations and their messages in a separate SQLite database.
"""

import json
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path

from config import config


DB_PATH = Path(config.DATA_DIR).resolve() / "conversations.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def current_time():
    return datetime.now(timezone.utc).isoformat()


def init_conversation_db():
    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_conversations_owner_updated
            ON conversations(owner_id, updated_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_messages_conversation
            ON messages(conversation_id, created_at)
        """)


def create_conversation(owner_id="local", title="New conversation"):
    conversation_id = uuid.uuid4().hex
    timestamp = current_time()

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO conversations (
                id, owner_id, title, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            conversation_id,
            owner_id,
            title,
            timestamp,
            timestamp
        ))

    return get_conversation(conversation_id, owner_id)


def list_conversations(owner_id="local"):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m
                ON m.conversation_id = c.id
            WHERE c.owner_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC
        """, (owner_id,)).fetchall()

    return [dict(row) for row in rows]


def get_conversation(conversation_id, owner_id="local"):
    with get_connection() as connection:

        conversation = connection.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE id = ? AND owner_id = ?
        """, (
            conversation_id,
            owner_id
        )).fetchone()

        if conversation is None:
            return None

        messages = connection.execute("""
            SELECT id, role, content, sources, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
        """, (conversation_id,)).fetchall()

    result = dict(conversation)
    result["messages"] = []

    for message in messages:
        item = dict(message)

        try:
            item["sources"] = json.loads(item["sources"])
        except (TypeError, json.JSONDecodeError):
            item["sources"] = []

        result["messages"].append(item)

    return result


def rename_conversation(conversation_id, title, owner_id="local"):
    title = title.strip()

    if not title:
        raise ValueError("Conversation title cannot be empty.")

    if len(title) > 100:
        raise ValueError("Conversation title cannot exceed 100 characters.")

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ? AND owner_id = ?
        """, (
            title,
            current_time(),
            conversation_id,
            owner_id
        ))

    return cursor.rowcount > 0


def delete_conversation(conversation_id, owner_id="local"):
    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM conversations
            WHERE id = ? AND owner_id = ?
        """, (
            conversation_id,
            owner_id
        ))

    return cursor.rowcount > 0


def add_message(
    conversation_id,
    role,
    content,
    sources=None,
    owner_id="local"
):
    if role not in {"user", "assistant"}:
        raise ValueError("Invalid message role.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")

    timestamp = current_time()
    message_id = uuid.uuid4().hex

    sources_json = json.dumps(
        sources or [],
        ensure_ascii=False,
        default=str
    )

    with get_connection() as connection:

        conversation = connection.execute("""
            SELECT id
            FROM conversations
            WHERE id = ? AND owner_id = ?
        """, (
            conversation_id,
            owner_id
        )).fetchone()

        if conversation is None:
            raise ValueError("Conversation not found.")

        connection.execute("""
            INSERT INTO messages (
                id,
                conversation_id,
                role,
                content,
                sources,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            message_id,
            conversation_id,
            role,
            content.strip(),
            sources_json,
            timestamp
        ))

        connection.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
        """, (
            timestamp,
            conversation_id
        ))

        # Use the first user message as the default title.
        if role == "user":
            connection.execute("""
                UPDATE conversations
                SET title = ?
                WHERE id = ?
                  AND title = 'New conversation'
            """, (
                content.strip()[:60],
                conversation_id
            ))

    return message_id


def get_recent_history(
    conversation_id,
    owner_id="local",
    limit=8
):
    conversation = get_conversation(
        conversation_id,
        owner_id
    )

    if conversation is None:
        return None

    messages = conversation["messages"]

    return [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in messages[-limit:]
    ]
    