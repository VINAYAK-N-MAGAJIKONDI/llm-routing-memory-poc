import math
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.orm_models import (
    ConversationORM,
    EpisodicMemoryORM,
    MemoryRetrievalLogORM,
    MessageORM,
    SemanticMemoryORM,
    UserPreferenceORM,
)
from app.memory.embeddings import EmbeddingService, get_embedding_service
from app.routing.router import GREETING_EXACT
from app.schemas.models import MemoryRetrievalSummary, RetrievedMemoryItem


MEMORY_TRIGGER_PHRASES = [
    "remember", "last time", "last week", "previously", "before", "told you",
    "we discussed", "earlier", "again", "keep thinking about", "history",
    "do you know", "what happened", "did i tell", "did i mention", "about my",
]


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) > 2 or t in {"ex"}}


def _keyword_overlap(query: str, target: str) -> float:
    q_toks = _tokenize(query)
    t_toks = _tokenize(target)
    if not q_toks or not t_toks:
        return 0.0
    inter = q_toks & t_toks
    return round(len(inter) / len(q_toks), 4)


def _recency_score(created_at: Optional[datetime]) -> float:
    if not created_at:
        return 0.5
    now = datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - created_at).total_seconds() / 86400.0)
    # Exponential decay with ~14 day half-life
    return round(math.exp(-0.05 * age_days), 4)


def _format_age_label(created_at: Optional[datetime]) -> str:
    if not created_at:
        return "Previous conversation"
    now = datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    days = int((now - created_at).total_seconds() // 86400)
    if days == 0:
        return "Conversation from today"
    if days == 1:
        return "Conversation from yesterday"
    return f"Conversation from {days} days ago"


class MemoryManager:
    def __init__(self, settings: Settings | None = None, embedder: EmbeddingService | None = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_service()

    async def get_working_memory(
        self, db: AsyncSession, conversation_id: str, user_id: str
    ) -> Tuple[Optional[ConversationORM], List[MessageORM]]:
        conv_res = await db.execute(
            select(ConversationORM).where(
                ConversationORM.id == conversation_id,
                ConversationORM.user_id == user_id,
            )
        )
        conv = conv_res.scalar_one_or_none()
        if conv is None:
            return None, []

        msg_res = await db.execute(
            select(MessageORM)
            .where(MessageORM.conversation_id == conversation_id, MessageORM.user_id == user_id)
            .order_by(MessageORM.created_at.desc())
            .limit(self.settings.working_memory_window)
        )
        msgs = list(reversed(msg_res.scalars().all()))
        return conv, msgs

    def should_retrieve_memory(
        self, message: str, agent: str
    ) -> Tuple[bool, str, List[str]]:
        cleaned = re.sub(r"[^\w\s']", "", message.lower()).strip()
        words = cleaned.split()

        # Simple greetings/acknowledgements do not trigger historical retrieval
        if cleaned in GREETING_EXACT or (len(words) <= 4 and agent == "lightweight_conversation"):
            if not any(p in cleaned for p in MEMORY_TRIGGER_PHRASES):
                return False, "No historical memory was required for this response.", []

        lower = message.lower()
        explicit_recall = any(p in lower for p in MEMORY_TRIGGER_PHRASES)

        if explicit_recall:
            return (
                True,
                "User explicitly referenced a previous discussion or past context.",
                ["episodic", "semantic", "preference"],
            )
        if agent == "guided_reflection":
            return (
                True,
                "Guided reflection benefits from user communication preferences and relevant history.",
                ["semantic", "preference", "episodic"],
            )
        if agent == "deep_listening":
            return (
                True,
                "Deep listening checks for relevant personal background and recurring themes.",
                ["episodic", "semantic", "preference"],
            )
        return False, "No historical memory was required for this response.", []

    async def retrieve(
        self,
        db: AsyncSession,
        user_id: str,
        conversation_id: str,
        query: str,
        agent: str,
        consent_to_memory: bool = True,
        top_k: Optional[int] = None,
    ) -> MemoryRetrievalSummary:
        start = time.perf_counter()

        if not consent_to_memory:
            latency = round((time.perf_counter() - start) * 1000, 2)
            return MemoryRetrievalSummary(
                retrieval_needed=False,
                retrieval_reason="User did not grant memory consent for this request.",
                memories_retrieved_count=0,
                memories_included_count=0,
                retrieval_latency_ms=latency,
                memories=[],
            )

        needed, reason, types = self.should_retrieve_memory(query, agent)
        if not needed:
            latency = round((time.perf_counter() - start) * 1000, 2)
            return MemoryRetrievalSummary(
                retrieval_needed=False,
                retrieval_reason=reason,
                memories_retrieved_count=0,
                memories_included_count=0,
                retrieval_latency_ms=latency,
                memories=[],
            )

        query_vec = self.embedder.embed(query)
        candidates: List[RetrievedMemoryItem] = []
        now = datetime.now(timezone.utc)
        w_sem = self.settings.memory_weight_semantic
        w_kw = self.settings.memory_weight_keyword
        w_rec = self.settings.memory_weight_recency

        # 1. Episodic memories
        if "episodic" in types:
            ep_res = await db.execute(
                select(EpisodicMemoryORM).where(
                    EpisodicMemoryORM.user_id == user_id,
                    EpisodicMemoryORM.consent_status == "granted",
                )
            )
            for ep in ep_res.scalars().all():
                if ep.conversation_id == conversation_id:
                    continue  # Avoid duplicating active working conversation
                sim = self.embedder.cosine_similarity(query_vec, ep.embedding)
                kw = _keyword_overlap(query, ep.summary + " " + " ".join(ep.topics or []))
                rec = _recency_score(ep.created_at)
                score = round(w_sem * sim + w_kw * kw + w_rec * rec, 4)
                candidates.append(
                    RetrievedMemoryItem(
                        memory_id=ep.id,
                        memory_type="episodic",
                        memory_category="conversation_summary",
                        content=ep.summary,
                        source_conversation_id=ep.conversation_id,
                        source_label=_format_age_label(ep.created_at),
                        similarity_score=round(sim, 4),
                        keyword_score=kw,
                        recency_score=rec,
                        combined_score=score,
                        reason=reason,
                        confidence=0.9,
                        included_in_prompt=True,
                        created_at=ep.created_at,
                    )
                )

        # 2. Semantic memories
        if "semantic" in types:
            sem_res = await db.execute(
                select(SemanticMemoryORM).where(
                    SemanticMemoryORM.user_id == user_id,
                    SemanticMemoryORM.consent_status == "granted",
                )
            )
            for sm in sem_res.scalars().all():
                if sm.expires_at is not None:
                    exp = sm.expires_at if sm.expires_at.tzinfo else sm.expires_at.replace(tzinfo=timezone.utc)
                    if exp < now:
                        continue
                sim = self.embedder.cosine_similarity(query_vec, sm.embedding)
                kw = _keyword_overlap(query, sm.memory_content + " " + sm.memory_category)
                rec = _recency_score(sm.created_at)
                score = round(w_sem * sim + w_kw * kw + w_rec * rec, 4)
                candidates.append(
                    RetrievedMemoryItem(
                        memory_id=sm.id,
                        memory_type="semantic",
                        memory_category=sm.memory_category,
                        content=sm.memory_content,
                        source_conversation_id=sm.source_conversation_id,
                        source_label=f"Personal knowledge ({sm.source_type})",
                        similarity_score=round(sim, 4),
                        keyword_score=kw,
                        recency_score=rec,
                        combined_score=score,
                        reason=reason,
                        confidence=sm.confidence,
                        included_in_prompt=True,
                        created_at=sm.created_at,
                    )
                )

        # 3. Explicit user preferences (procedural/style)
        if "preference" in types:
            pref_res = await db.execute(
                select(UserPreferenceORM).where(UserPreferenceORM.user_id == user_id)
            )
            for pref in pref_res.scalars().all():
                content = f"User preference - {pref.preference_key}: {pref.preference_value}"
                sim = self.embedder.cosine_similarity(query_vec, self.embedder.embed(content))
                kw = _keyword_overlap(query, content)
                rec = _recency_score(pref.updated_at)
                score = round(w_sem * sim + w_kw * kw + w_rec * rec, 4)
                # Always boost communication style preferences during guided reflection
                if agent == "guided_reflection" and "style" in pref.preference_key.lower():
                    score = max(score, 0.72)
                candidates.append(
                    RetrievedMemoryItem(
                        memory_id=pref.id,
                        memory_type="preference",
                        memory_category="user_preference",
                        content=content,
                        source_conversation_id=None,
                        source_label="Explicit user preference",
                        similarity_score=round(sim, 4),
                        keyword_score=kw,
                        recency_score=rec,
                        combined_score=score,
                        reason=reason,
                        confidence=1.0,
                        included_in_prompt=True,
                        created_at=pref.updated_at,
                    )
                )

        # Threshold filter, deduplicate by content, sort descending, take top-K
        k = top_k or self.settings.memory_top_k
        is_dense = self.embedder.provider_name == "fastembed"
        filtered = []
        for c in candidates:
            if c.combined_score < self.settings.memory_min_score:
                continue
            # Dense transformer embeddings (e.g., BGE-small) assign ~0.52-0.58 to unrelated text;
            # require higher semantic alignment or explicit keyword match when using dense vectors.
            if is_dense and not (
                c.similarity_score >= 0.62
                or c.keyword_score > 0
                or (agent == "guided_reflection" and c.memory_type == "preference")
            ):
                continue
            filtered.append(c)

        filtered.sort(key=lambda x: x.combined_score, reverse=True)

        seen_contents: set[str] = set()
        selected: List[RetrievedMemoryItem] = []
        for item in filtered:
            norm = item.content.strip().lower()
            if norm in seen_contents:
                continue
            seen_contents.add(norm)
            selected.append(item)
            if len(selected) >= k:
                break

        # Update last_accessed_at for retrieved semantic memories
        selected_sem_ids = {m.memory_id for m in selected if m.memory_type == "semantic"}
        if selected_sem_ids:
            sem_update_res = await db.execute(
                select(SemanticMemoryORM).where(SemanticMemoryORM.id.in_(selected_sem_ids))
            )
            accessed_ts = datetime.now(timezone.utc)
            for sm in sem_update_res.scalars().all():
                sm.last_accessed_at = accessed_ts

        latency = round((time.perf_counter() - start) * 1000, 2)
        return MemoryRetrievalSummary(
            retrieval_needed=True,
            retrieval_reason=reason if selected else "Memory search ran, but no stored memories met the relevance threshold.",
            memories_retrieved_count=len(selected),
            memories_included_count=sum(1 for m in selected if m.included_in_prompt),
            retrieval_latency_ms=latency,
            memories=selected,
        )

    async def log_retrieval(
        self,
        db: AsyncSession,
        user_id: str,
        conversation_id: str,
        message_id: Optional[str],
        query: str,
        summary: MemoryRetrievalSummary,
    ) -> MemoryRetrievalLogORM:
        log = MemoryRetrievalLogORM(
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            query_text=query[:500],
            retrieval_needed=summary.retrieval_needed,
            retrieved_memory_ids=[m.memory_id for m in summary.memories],
            retrieval_scores={m.memory_id: m.combined_score for m in summary.memories},
            retrieval_reason=summary.retrieval_reason,
            context_included=summary.memories_included_count > 0,
            retrieval_latency_ms=summary.retrieval_latency_ms,
        )
        db.add(log)
        return log

    async def extract_and_store_memories(
        self,
        db: AsyncSession,
        user_id: str,
        conversation: ConversationORM,
        user_message: MessageORM,
        consent_to_memory: bool = True,
        structured_extraction: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Extract explicit personal facts/preferences (never temporary emotional states)
        and generate/update episodic conversation summaries when threshold is reached.
        Returns count of new semantic memories stored.
        """
        if not consent_to_memory:
            return 0

        text = user_message.content.strip()
        lower = text.lower()

        # 1. Explicit personal knowledge / life-event / preference extraction
        # (Strictly excludes temporary moods like "I feel sad" as permanent facts)
        extracted: List[Tuple[str, str, str, float]] = []  # (content, category, source_type, confidence)

        if "prefer short" in lower or "short reflective question" in lower or "short questions" in lower:
            extracted.append((
                "User prefers short, reflective questions instead of long explanations.",
                "communication_preference",
                "explicit_user_statement",
                0.95,
            ))
        if "one question at a time" in lower:
            extracted.append((
                "User prefers one question at a time during reflection.",
                "procedural_preference",
                "explicit_user_statement",
                0.95,
            ))
        if any(p in lower for p in ["i am a student", "i'm a student", "university student", "college student"]):
            extracted.append((
                "User is a university/college student.",
                "personal_context",
                "explicit_user_statement",
                0.95,
            ))
        if any(p in lower for p in ["exam", "exams", "examination", "midterm", "finals"]):
            extracted.append((
                "User has mentioned examination-related stress.",
                "recurring_stressor",
                "explicit_user_statement",
                0.95,
            ))
        if any(p in lower for p in ["broke up", "breakup", "break up", "my ex", "divorce", "separated"]):
            extracted.append((
                "User mentioned experiencing a breakup with an ex or ending of a romantic relationship.",
                "relationship_context",
                "explicit_user_statement",
                0.95,
            ))
        if any(p in lower for p in ["argument with", "fight with", "friendship", "closest friend", "my friend"]):
            extracted.append((
                "User mentioned navigating interpersonal or friendship-related stress.",
                "relationship_context",
                "explicit_user_statement",
                0.92,
            ))
        if any(p in lower for p in ["disappointing my family", "family expectations", "my parents", "family conflict", "family pressure"]):
            extracted.append((
                "User mentioned navigating family expectations or family pressure.",
                "personal_context",
                "explicit_user_statement",
                0.95,
            ))
        if any(p in lower for p in ["my job", "workplace", "my boss", "work burnout", "career stress"]):
            extracted.append((
                "User mentioned work or career-related responsibilities and stress.",
                "personal_context",
                "explicit_user_statement",
                0.92,
            ))
        if any(p in lower for p in ["sleeping poorly", "can't sleep", "cant sleep", "insomnia", "sleep difficulties", "daily routine"]):
            extracted.append((
                "User mentioned ongoing sleep or daily routine difficulties.",
                "recurring_stressor",
                "explicit_user_statement",
                0.92,
            ))
        if any(p in lower for p in ["panic attack", "panic attacks"]):
            extracted.append((
                "User mentioned experiencing panic attack episodes.",
                "recurring_stressor",
                "explicit_user_statement",
                0.95,
            ))

        # Explicit preference syncing if stated in conversation
        if "prefer online" in lower or "online session" in lower:
            extracted.append((
                "User prefers online counseling modality.",
                "user_preference",
                "explicit_user_statement",
                0.95,
            ))
            await self._upsert_preference(db, user_id, "preferred_modality", "online")
        elif "prefer in-person" in lower or "in person session" in lower:
            extracted.append((
                "User prefers in-person counseling modality.",
                "user_preference",
                "explicit_user_statement",
                0.95,
            ))
            await self._upsert_preference(db, user_id, "preferred_modality", "in-person")

        # AI-interpreted durable themes from Deep Listening (marked distinctly with lower confidence)
        transient_moods = {"sad", "sadness", "tired", "angry", "upset", "crying", "happy", "fine", "okay"}
        if structured_extraction and isinstance(structured_extraction.get("explicit_concerns"), list):
            for concern in structured_extraction["explicit_concerns"][:2]:
                c_str = str(concern).strip()
                if len(c_str) >= 8 and c_str.lower() not in transient_moods and not extracted:
                    extracted.append((
                        f"AI-noted discussion focus: {c_str}.",
                        "conversation_focus",
                        "deep_listening_extraction",
                        0.78,
                    ))

        created_count = 0
        for content, category, source_type, conf in extracted:
            existing = await db.execute(
                select(SemanticMemoryORM).where(
                    SemanticMemoryORM.user_id == user_id,
                    SemanticMemoryORM.memory_content == content,
                )
            )
            if existing.scalar_one_or_none() is None:
                db.add(
                    SemanticMemoryORM(
                        user_id=user_id,
                        memory_content=content,
                        memory_category=category,
                        source_type=source_type,
                        source_conversation_id=conversation.id,
                        source_message_ids=[user_message.id],
                        embedding=self.embedder.embed(content),
                        confidence=conf,
                        consent_status="granted",
                    )
                )
                created_count += 1

        # 2. Episodic summary generation/update when conversation reaches threshold
        msg_res = await db.execute(
            select(MessageORM)
            .where(MessageORM.conversation_id == conversation.id)
            .order_by(MessageORM.created_at.asc())
        )
        all_msgs = msg_res.scalars().all()
        user_msgs = [m for m in all_msgs if m.role == "user"]
        if len(user_msgs) >= self.settings.episodic_summary_threshold:
            if not conversation.summary_generated:
                await self.build_episodic_summary(db, user_id, conversation, all_msgs)
            elif len(user_msgs) % self.settings.episodic_summary_threshold == 0:
                await self.build_episodic_summary(db, user_id, conversation, all_msgs, update_existing=True)

        return created_count

    async def _upsert_preference(
        self, db: AsyncSession, user_id: str, key: str, value: Any
    ) -> None:
        res = await db.execute(
            select(UserPreferenceORM).where(
                UserPreferenceORM.user_id == user_id,
                UserPreferenceORM.preference_key == key,
            )
        )
        pref = res.scalar_one_or_none()
        if pref is None:
            db.add(UserPreferenceORM(user_id=user_id, preference_key=key, preference_value=value))
        else:
            pref.preference_value = value

    async def build_episodic_summary(
        self,
        db: AsyncSession,
        user_id: str,
        conversation: ConversationORM,
        messages: Optional[List[MessageORM]] = None,
        update_existing: bool = False,
    ) -> EpisodicMemoryORM:
        if messages is None:
            msg_res = await db.execute(
                select(MessageORM)
                .where(MessageORM.conversation_id == conversation.id)
                .order_by(MessageORM.created_at.asc())
            )
            messages = msg_res.scalars().all()

        user_texts = [m.content.strip() for m in messages if m.role == "user"]
        combined = " ".join(user_texts)
        topics = []
        for kw, label in [
            ("exam", "examinations"), ("family", "family"), ("friend", "friendships"),
            ("work", "work"), ("sleep", "sleep"), ("routine", "daily_routine"),
            ("anxious", "anxiety"), ("stress", "stress"), ("broke up", "breakup"),
            ("breakup", "breakup"), ("ex", "relationship"), ("panic", "panic"),
            ("trauma", "trauma"), ("grief", "grief"), ("burnout", "burnout"),
            ("hopeless", "acute_distress"), ("sad", "low_mood"),
        ]:
            if kw in combined.lower() and label not in topics:
                topics.append(label)
        if not topics:
            topics = ["general_wellbeing"]

        snippet = "; ".join(t[:120] for t in user_texts[:4])
        summary = f"User discussed {', '.join(topics)}: {snippet}"[:600]

        if update_existing:
            existing_res = await db.execute(
                select(EpisodicMemoryORM)
                .where(
                    EpisodicMemoryORM.user_id == user_id,
                    EpisodicMemoryORM.conversation_id == conversation.id,
                )
                .order_by(EpisodicMemoryORM.created_at.desc())
                .limit(1)
            )
            existing_ep = existing_res.scalar_one_or_none()
            if existing_ep is not None:
                existing_ep.summary = summary
                existing_ep.topics = topics
                existing_ep.embedding = self.embedder.embed(summary)
                conversation.summary_generated = True
                return existing_ep

        ep = EpisodicMemoryORM(
            user_id=user_id,
            conversation_id=conversation.id,
            summary=summary,
            topics=topics,
            entities=[],
            embedding=self.embedder.embed(summary),
            consent_status="granted",
        )
        db.add(ep)
        conversation.summary_generated = True
        return ep
