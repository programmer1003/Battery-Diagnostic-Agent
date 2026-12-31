"""Conversation memory primitives used by the diagnostic service.

Redis is the short-term store for recent conversation turns and transient
session data. PostgreSQL stores durable conversation records and structured
diagnostic facts. The two stores intentionally have different retention
policies so a Redis eviction cannot erase the audit trail.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import redis
from sqlalchemy import DateTime, String, Text, create_engine, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ConversationMessage(Base):
    """Durable copy of each user, assistant, tool, and reviewer message."""

    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(String(100), index=True)
    role: Mapped[str] = mapped_column(String(30))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class DiagnosticRecord(Base):
    """Durable diagnosis summary; raw CSV remains temporary data."""

    __tablename__ = "diagnostic_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(String(100), index=True)
    query: Mapped[str] = mapped_column(Text)
    diagnosis: Mapped[str] = mapped_column(Text)
    risk_level: Mapped[str] = mapped_column(String(20), default="unknown")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AgentSession(Base):
    """Persistent metadata needed to rebuild a workflow after restart."""

    __tablename__ = "agent_sessions"

    session_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    collection_name: Mapped[str] = mapped_column(String(120))
    chunks_json: Mapped[str] = mapped_column(Text)
    # Hashed API-key id of the caller that built the session; used for access checks.
    owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class MemoryStore:
    """Small storage adapter shared by API nodes.

    Redis keeps only recent messages. PostgreSQL receives an append-only copy
    so the conversation can be reconstructed after Redis expiry or restart.
    """

    def __init__(self) -> None:
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        database_url = os.environ["DATABASE_URL"]
        self.short_term_limit = int(os.getenv("SHORT_TERM_MEMORY_TURNS", "10")) * 2
        self.redis = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=3)
        self.engine = create_engine(database_url, pool_pre_ping=True)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_tables(self) -> None:
        Base.metadata.create_all(self.engine)
        # create_all does not add columns to existing tables.
        if self.engine.dialect.name == "postgresql":
            with self.engine.begin() as conn:
                conn.execute(text("ALTER TABLE agent_sessions ADD COLUMN IF NOT EXISTS owner VARCHAR(64)"))

    def check(self) -> None:
        """Raise if either store is unreachable."""
        self.redis.ping()
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def close(self) -> None:
        self.engine.dispose()
        self.redis.close()

    def _key(self, conversation_id: str) -> str:
        return f"conversation:{conversation_id}:messages"

    def append_message(self, conversation_id: str, role: str, content: str) -> None:
        """Write PostgreSQL (source of truth) first, then the Redis window. Either failure raises."""
        with self.Session.begin() as session:
            session.add(ConversationMessage(conversation_id=conversation_id, role=role, content=content))
        payload = {"role": role, "content": content, "created_at": utc_now().isoformat()}
        key = self._key(conversation_id)
        pipe = self.redis.pipeline()
        pipe.rpush(key, json.dumps(payload, ensure_ascii=False))
        pipe.ltrim(key, -self.short_term_limit, -1)
        pipe.expire(key, int(os.getenv("SHORT_TERM_MEMORY_TTL", "86400")))
        pipe.execute()

    def recent_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Recent turns from Redis; after the window expires, reload them from
        PostgreSQL and warm Redis again. Connection errors raise."""
        key = self._key(conversation_id)
        cached = [json.loads(item) for item in self.redis.lrange(key, 0, -1)]
        if cached:
            return cached
        with self.Session() as session:
            rows = session.execute(
                select(ConversationMessage)
                .where(ConversationMessage.conversation_id == conversation_id)
                .order_by(ConversationMessage.created_at.desc())
                .limit(self.short_term_limit)
            ).scalars().all()
        messages = [
            {"role": row.role, "content": row.content, "created_at": row.created_at.isoformat()}
            for row in reversed(rows)
        ]
        if messages:
            pipe = self.redis.pipeline()
            pipe.rpush(key, *[json.dumps(m, ensure_ascii=False) for m in messages])
            pipe.expire(key, int(os.getenv("SHORT_TERM_MEMORY_TTL", "86400")))
            pipe.execute()
        return messages
    def save_diagnosis(self, conversation_id: str, query: str, diagnosis: str, risk_level: str = "unknown") -> None:
        with self.Session.begin() as session:
            session.add(
                DiagnosticRecord(
                    conversation_id=conversation_id,
                    query=query,
                    diagnosis=diagnosis,
                    risk_level=risk_level,
                )
            )

    def save_agent_session(self, session_id: str, collection_name: str, chunks: list[str],
                           owner: str | None = None) -> None:
        payload = json.dumps(chunks, ensure_ascii=False)
        with self.Session.begin() as session:
            record = session.get(AgentSession, session_id)
            if record is None:
                session.add(
                    AgentSession(
                        session_id=session_id,
                        collection_name=collection_name,
                        chunks_json=payload,
                        owner=owner,
                    )
                )
            else:
                record.collection_name = collection_name
                record.chunks_json = payload
                if owner is not None:
                    record.owner = owner
                record.updated_at = utc_now()

    def get_agent_session(self, session_id: str) -> dict[str, Any] | None:
        with self.Session() as session:
            record = session.get(AgentSession, session_id)
            if record is None:
                return None
            return {
                "session_id": record.session_id,
                "collection_name": record.collection_name,
                "chunks": json.loads(record.chunks_json),
                "updated_at": record.updated_at.isoformat() if record.updated_at else None,
            }

    def get_session_owner(self, session_id: str) -> str | None:
        with self.Session() as session:
            record = session.get(AgentSession, session_id)
            return record.owner if record is not None else None
