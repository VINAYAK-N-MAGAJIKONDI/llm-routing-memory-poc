from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Compatible with both SQLite (String/JSON) and Supabase PostgreSQL (UUID/pgvector)
UUID_COL = String(64).with_variant(PG_UUID(as_uuid=False), "postgresql")
VEC_COL = JSON().with_variant(Vector(384), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class UserORM(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    display_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class UserPreferenceORM(Base):
    __tablename__ = "user_preferences"
    __table_args__ = (UniqueConstraint("user_id", "preference_key", name="uq_user_pref"),)

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    preference_key: Mapped[str] = mapped_column(String(128), nullable=False)
    preference_value: Mapped[Any] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class ConversationORM(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(255), default="New Conversation")
    active_agent: Mapped[str] = mapped_column(String(64), default="lightweight_conversation")
    conversation_state: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    summary_generated: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class MessageORM(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    conversation_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    selected_agent: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    selected_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    selected_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    routing_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    input_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    memory_retrieved: Mapped[bool] = mapped_column(Boolean, default=False)
    memory_included: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EpisodicMemoryORM(Base):
    __tablename__ = "episodic_memories"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    topics: Mapped[List[str]] = mapped_column(JSON, default=list)
    entities: Mapped[List[str]] = mapped_column(JSON, default=list)
    embedding: Mapped[Optional[List[float]]] = mapped_column(VEC_COL, nullable=True)
    consent_status: Mapped[str] = mapped_column(String(32), default="granted")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SemanticMemoryORM(Base):
    __tablename__ = "semantic_memories"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    memory_content: Mapped[str] = mapped_column(Text, nullable=False)
    memory_category: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(64), default="explicit_user_statement")
    source_conversation_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True)
    source_message_ids: Mapped[List[str]] = mapped_column(JSON, default=list)
    embedding: Mapped[Optional[List[float]]] = mapped_column(VEC_COL, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.9)
    consent_status: Mapped[str] = mapped_column(String(32), default="granted")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_accessed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class MemoryRetrievalLogORM(Base):
    __tablename__ = "memory_retrieval_logs"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True)
    message_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    retrieval_needed: Mapped[bool] = mapped_column(Boolean, default=False)
    retrieved_memory_ids: Mapped[List[str]] = mapped_column(JSON, default=list)
    retrieval_scores: Mapped[Dict[str, float]] = mapped_column(JSON, default=dict)
    retrieval_reason: Mapped[str] = mapped_column(Text, nullable=False)
    context_included: Mapped[bool] = mapped_column(Boolean, default=False)
    retrieval_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelExecutionLogORM(Base):
    __tablename__ = "model_execution_logs"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True)
    message_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True)
    agent: Mapped[str] = mapped_column(String(64), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    routing_reason: Mapped[str] = mapped_column(Text, nullable=False)
    routing_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    input_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    memory_retrieval_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_request_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_from_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    fallback_from_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    error_status: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    simulation_mode: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TherapistORM(Base):
    __tablename__ = "therapists"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    credentials: Mapped[str] = mapped_column(String(128), nullable=False)
    verification_status: Mapped[str] = mapped_column(String(64), default="fictional_demo_unverified")
    experience_years: Mapped[int] = mapped_column(Integer, nullable=False)
    languages: Mapped[List[str]] = mapped_column(JSON, default=list)
    expertise: Mapped[List[str]] = mapped_column(JSON, default=list)
    approaches: Mapped[List[str]] = mapped_column(JSON, default=list)
    modalities: Mapped[List[str]] = mapped_column(JSON, default=list)
    fee: Mapped[float] = mapped_column(Float, nullable=False)
    availability: Mapped[str] = mapped_column(String(128), nullable=False)
    location: Mapped[str] = mapped_column(String(128), nullable=False)
    profile_description: Mapped[str] = mapped_column(Text, nullable=False)
    professional_experience: Mapped[str] = mapped_column(Text, nullable=False)
    client_feedback_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    client_feedback_count: Mapped[int] = mapped_column(Integer, default=0)
    is_fictional_demo: Mapped[bool] = mapped_column(Boolean, default=True)
    embedding: Mapped[Optional[List[float]]] = mapped_column(VEC_COL, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RecommendationEventORM(Base):
    __tablename__ = "recommendation_events"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(UUID_COL, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True)
    message_id: Mapped[Optional[str]] = mapped_column(UUID_COL, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True, index=True)
    trigger_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    preferences_snapshot: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    recommended_therapist_ids: Mapped[List[str]] = mapped_column(JSON, default=list)
    ranking_scores: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    recommendation_payload: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    ranking_version: Mapped[str] = mapped_column(String(32), default="v1.0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
