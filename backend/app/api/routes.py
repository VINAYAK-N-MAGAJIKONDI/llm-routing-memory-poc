from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import MindCareOrchestrator
from app.core.config import get_settings
from app.database.db import DEFAULT_DEMO_USER_ID, get_db
from app.database.orm_models import (
    ConversationORM,
    EpisodicMemoryORM,
    MemoryRetrievalLogORM,
    MessageORM,
    ModelExecutionLogORM,
    RecommendationEventORM,
    SemanticMemoryORM,
    TherapistORM,
    UserORM,
    UserPreferenceORM,
)
from app.memory.manager import MemoryManager
from app.recommendations.engine import TherapistRecommendationEngine, ensure_therapists_seeded
from app.schemas.models import (
    ChatRequest,
    ChatResponse,
    ChatTherapistRecommendation,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    MemoryRetrievalSummary,
    MemorySearchRequest,
    MessageItem,
    PreferenceUpdateRequest,
    RetrievedMemoryItem,
    TherapistMatchRequest,
    TherapistMatchResponse,
    TherapistProfile,
)

router = APIRouter()
orchestrator = MindCareOrchestrator()
memory_manager = MemoryManager()
rec_engine = TherapistRecommendationEngine()


async def resolve_user_id(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    db: AsyncSession = Depends(get_db),
) -> str:
    uid = (x_user_id or DEFAULT_DEMO_USER_ID).strip()
    if get_settings().effective_database_url:
        try:
            uuid.UUID(uid)
        except ValueError:
            uid = str(uuid.uuid5(uuid.NAMESPACE_DNS, uid))
    res = await db.execute(select(UserORM).where(UserORM.id == uid))
    if res.scalar_one_or_none() is None:
        db.add(UserORM(id=uid, email=f"{uid}@local.poc", display_name="User"))
        await db.commit()
    return uid


@router.get("/health")
async def health_check(db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    settings = get_settings()
    db_ok = True
    try:
        await db.execute(select(1))
    except Exception:
        db_ok = False

    providers = []
    for p in orchestrator.registry.providers.values():
        providers.append(await p.health_check())

    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "error",
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "providers": providers,
    }


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    effective_user = payload.user_id or user_id
    if effective_user != user_id:
        raise HTTPException(status_code=403, detail="Cross-user access denied")
    return await orchestrator.handle_chat(db=db, req=payload, user_id=user_id)


@router.get("/conversations", response_model=List[ConversationSummary])
async def list_conversations(
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> List[ConversationSummary]:
    res = await db.execute(
        select(ConversationORM)
        .where(ConversationORM.user_id == user_id)
        .order_by(desc(ConversationORM.updated_at))
        .limit(50)
    )
    convs = res.scalars().all()
    if not convs:
        return []

    # Batch count messages in a single query instead of an N+1 query loop
    counts_res = await db.execute(
        select(MessageORM.conversation_id, func.count(MessageORM.id))
        .where(MessageORM.user_id == user_id)
        .group_by(MessageORM.conversation_id)
    )
    msg_counts = dict(counts_res.all())

    return [
        ConversationSummary(
            id=c.id,
            user_id=c.user_id,
            title=c.title,
            active_agent=c.active_agent,
            conversation_state=c.conversation_state or {},
            summary_generated=c.summary_generated,
            message_count=msg_counts.get(c.id, 0),
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in convs
    ]


@router.post("/conversations", response_model=ConversationSummary)
async def create_conversation(
    payload: ConversationCreate,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> ConversationSummary:
    conv = ConversationORM(
        user_id=user_id,
        title=payload.title or "New Conversation",
        active_agent="lightweight_conversation",
        conversation_state={},
    )
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return ConversationSummary(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        active_agent=conv.active_agent,
        conversation_state=conv.conversation_state or {},
        summary_generated=conv.summary_generated,
        message_count=0,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> ConversationDetail:
    res = await db.execute(
        select(ConversationORM).where(
            ConversationORM.id == conversation_id,
            ConversationORM.user_id == user_id,
        )
    )
    conv = res.scalar_one_or_none()
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    msg_res = await db.execute(
        select(MessageORM)
        .where(MessageORM.conversation_id == conversation_id, MessageORM.user_id == user_id)
        .order_by(MessageORM.created_at.asc())
    )
    raw_msgs = msg_res.scalars().all()

    exec_res = await db.execute(
        select(ModelExecutionLogORM).where(
            ModelExecutionLogORM.conversation_id == conversation_id,
            ModelExecutionLogORM.user_id == user_id,
        )
    )
    exec_by_msg = {e.message_id: e for e in exec_res.scalars().all() if e.message_id}

    memlog_res = await db.execute(
        select(MemoryRetrievalLogORM).where(
            MemoryRetrievalLogORM.conversation_id == conversation_id,
            MemoryRetrievalLogORM.user_id == user_id,
        )
    )
    memlog_by_msg = {m.message_id: m for m in memlog_res.scalars().all() if m.message_id}

    rec_res = await db.execute(
        select(RecommendationEventORM).where(
            RecommendationEventORM.conversation_id == conversation_id,
            RecommendationEventORM.user_id == user_id,
        )
    )
    rec_by_msg = {r.message_id: r for r in rec_res.scalars().all() if r.message_id}

    # Resolve any referenced memory IDs across this conversation
    all_mem_ids: set[str] = set()
    for ml in memlog_by_msg.values():
        all_mem_ids.update(ml.retrieved_memory_ids or [])
    mem_lookup = await _resolve_memory_lookup(db, user_id, all_mem_ids)

    msgs: List[MessageItem] = []
    for m in raw_msgs:
        ex_log = exec_by_msg.get(m.id)
        ml_log = memlog_by_msg.get(m.id)
        rec_ev = rec_by_msg.get(m.id)

        mem_summary: Optional[MemoryRetrievalSummary] = None
        if ml_log is not None:
            resolved_items: List[RetrievedMemoryItem] = []
            scores = ml_log.retrieval_scores or {}
            for mid in (ml_log.retrieved_memory_ids or []):
                info = mem_lookup.get(mid)
                if info:
                    resolved_items.append(
                        RetrievedMemoryItem(
                            memory_id=mid,
                            memory_type=info["memory_type"],  # type: ignore
                            memory_category=info.get("memory_category", "memory"),
                            content=info["content"],
                            source_label=info.get("source_label", "Stored memory"),
                            similarity_score=scores.get(mid, 0.0),
                            keyword_score=0.0,
                            recency_score=0.0,
                            combined_score=scores.get(mid, 0.0),
                            reason=ml_log.retrieval_reason,
                            included_in_prompt=ml_log.context_included,
                        )
                    )
            mem_summary = MemoryRetrievalSummary(
                retrieval_needed=ml_log.retrieval_needed,
                retrieval_reason=ml_log.retrieval_reason,
                memories_retrieved_count=len(ml_log.retrieved_memory_ids or []),
                memories_included_count=len(resolved_items) if ml_log.context_included else 0,
                retrieval_latency_ms=ml_log.retrieval_latency_ms,
                memories=resolved_items,
            )

        rec_obj: Optional[ChatTherapistRecommendation] = None
        if rec_ev is not None and rec_ev.recommendation_payload:
            try:
                rec_obj = ChatTherapistRecommendation.model_validate(rec_ev.recommendation_payload)
            except Exception:
                rec_obj = None

        msgs.append(
            MessageItem(
                id=m.id,
                conversation_id=m.conversation_id,
                role=m.role,  # type: ignore
                content=m.content,
                selected_agent=m.selected_agent,
                selected_provider=m.selected_provider,
                selected_model=m.selected_model,
                routing_reason=m.routing_reason,
                routing_confidence=ex_log.routing_confidence if ex_log else None,
                input_tokens=m.input_tokens,
                output_tokens=m.output_tokens,
                total_tokens=m.total_tokens,
                latency_ms=m.latency_ms,
                memory_retrieval_latency_ms=ex_log.memory_retrieval_latency_ms if ex_log else None,
                total_request_latency_ms=ex_log.total_request_latency_ms if ex_log else None,
                memory_retrieved=m.memory_retrieved,
                memory_included=m.memory_included,
                fallback_used=m.fallback_used,
                fallback_from_provider=ex_log.fallback_from_provider if ex_log else None,
                error_status=ex_log.error_status if ex_log else None,
                simulation_mode=bool(ex_log.simulation_mode) if ex_log else False,
                safety_triggered=(m.selected_agent == "crisis_safety"),
                memory_retrieval=mem_summary,
                therapist_recommendation=rec_obj,
                created_at=m.created_at,
            )
        )
    return ConversationDetail(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        active_agent=conv.active_agent,
        conversation_state=conv.conversation_state or {},
        summary_generated=conv.summary_generated,
        message_count=len(msgs),
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=msgs,
    )


@router.post("/conversations/{conversation_id}/summarize")
async def rebuild_conversation_summary(
    conversation_id: str,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    res = await db.execute(
        select(ConversationORM).where(
            ConversationORM.id == conversation_id,
            ConversationORM.user_id == user_id,
        )
    )
    conv = res.scalar_one_or_none()
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    ep = await memory_manager.build_episodic_summary(db=db, user_id=user_id, conversation=conv)
    await db.commit()
    await db.refresh(ep)
    return {"id": ep.id, "summary": ep.summary, "topics": ep.topics, "created_at": ep.created_at}


@router.get("/memories")
async def list_memories(
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    ep_res = await db.execute(
        select(EpisodicMemoryORM)
        .where(EpisodicMemoryORM.user_id == user_id)
        .order_by(desc(EpisodicMemoryORM.created_at))
        .limit(50)
    )
    sem_res = await db.execute(
        select(SemanticMemoryORM)
        .where(SemanticMemoryORM.user_id == user_id)
        .order_by(desc(SemanticMemoryORM.created_at))
        .limit(100)
    )
    pref_res = await db.execute(
        select(UserPreferenceORM)
        .where(UserPreferenceORM.user_id == user_id)
        .limit(50)
    )
    return {
        "episodic": [
            {
                "id": e.id,
                "conversation_id": e.conversation_id,
                "summary": e.summary,
                "topics": e.topics,
                "consent_status": e.consent_status,
                "created_at": e.created_at,
            }
            for e in ep_res.scalars().all()
        ],
        "semantic": [
            {
                "id": s.id,
                "memory_content": s.memory_content,
                "memory_category": s.memory_category,
                "source_type": s.source_type,
                "source_conversation_id": s.source_conversation_id,
                "source_message_ids": s.source_message_ids,
                "confidence": s.confidence,
                "consent_status": s.consent_status,
                "created_at": s.created_at,
                "last_accessed_at": s.last_accessed_at,
                "expires_at": s.expires_at,
            }
            for s in sem_res.scalars().all()
        ],
        "preferences": [
            {
                "id": p.id,
                "preference_key": p.preference_key,
                "preference_value": p.preference_value,
                "updated_at": p.updated_at,
            }
            for p in pref_res.scalars().all()
        ],
    }


@router.post("/memories/search")
async def search_memories(
    payload: MemorySearchRequest,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    summary = await memory_manager.retrieve(
        db=db,
        user_id=user_id,
        conversation_id="",
        query=payload.query,
        agent="deep_listening",
        consent_to_memory=True,
        top_k=payload.top_k,
    )
    return summary.model_dump()


@router.delete("/memories/{memory_id}")
async def delete_memory(
    memory_id: str,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    for model_cls, label in [
        (SemanticMemoryORM, "semantic"),
        (EpisodicMemoryORM, "episodic"),
        (UserPreferenceORM, "preference"),
    ]:
        res = await db.execute(
            select(model_cls).where(model_cls.id == memory_id, model_cls.user_id == user_id)
        )
        obj = res.scalar_one_or_none()
        if obj is not None:
            await db.delete(obj)
            await db.commit()
            return {"deleted": True, "id": memory_id, "memory_type": label}

    raise HTTPException(status_code=404, detail="Memory not found for this user")


@router.put("/preferences")
async def update_preferences(
    payload: PreferenceUpdateRequest,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    updated = []
    for key, val in payload.preferences.items():
        res = await db.execute(
            select(UserPreferenceORM).where(
                UserPreferenceORM.user_id == user_id,
                UserPreferenceORM.preference_key == key,
            )
        )
        pref = res.scalar_one_or_none()
        if pref is None:
            pref = UserPreferenceORM(user_id=user_id, preference_key=key, preference_value=val)
            db.add(pref)
        else:
            pref.preference_value = val
        updated.append(key)
    await db.commit()
    return {"updated": updated}


@router.get("/model-logs")
async def get_model_logs(
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    agent: Optional[str] = Query(default=None),
    has_error: Optional[bool] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> List[Dict[str, Any]]:
    stmt = select(ModelExecutionLogORM).where(ModelExecutionLogORM.user_id == user_id)
    if provider:
        stmt = stmt.where(ModelExecutionLogORM.provider == provider)
    if model:
        stmt = stmt.where(ModelExecutionLogORM.model == model)
    if agent:
        stmt = stmt.where(ModelExecutionLogORM.agent == agent)
    if has_error is True:
        stmt = stmt.where(ModelExecutionLogORM.error_status.is_not(None))
    elif has_error is False:
        stmt = stmt.where(ModelExecutionLogORM.error_status.is_(None))

    stmt = stmt.order_by(desc(ModelExecutionLogORM.created_at)).limit(limit)
    res = await db.execute(stmt)
    return [
        {
            "id": l.id,
            "conversation_id": l.conversation_id,
            "message_id": l.message_id,
            "agent": l.agent,
            "provider": l.provider,
            "model": l.model,
            "routing_reason": l.routing_reason,
            "routing_confidence": l.routing_confidence,
            "input_tokens": l.input_tokens,
            "output_tokens": l.output_tokens,
            "total_tokens": l.total_tokens,
            "latency_ms": l.latency_ms,
            "memory_retrieval_latency_ms": l.memory_retrieval_latency_ms,
            "total_request_latency_ms": l.total_request_latency_ms,
            "fallback_used": l.fallback_used,
            "fallback_from_provider": l.fallback_from_provider,
            "error_status": l.error_status,
            "simulation_mode": l.simulation_mode,
            "created_at": l.created_at,
        }
        for l in res.scalars().all()
    ]


async def _resolve_memory_lookup(
    db: AsyncSession, user_id: str, memory_ids: set[str]
) -> Dict[str, Dict[str, str]]:
    if not memory_ids:
        return {}
    lookup: Dict[str, Dict[str, str]] = {}
    ep_res = await db.execute(
        select(EpisodicMemoryORM).where(
            EpisodicMemoryORM.user_id == user_id,
            EpisodicMemoryORM.id.in_(memory_ids),
        )
    )
    for ep in ep_res.scalars().all():
        lookup[ep.id] = {
            "memory_type": "episodic",
            "memory_category": "conversation_summary",
            "content": ep.summary,
            "source_label": "Episodic summary",
        }
    sem_res = await db.execute(
        select(SemanticMemoryORM).where(
            SemanticMemoryORM.user_id == user_id,
            SemanticMemoryORM.id.in_(memory_ids),
        )
    )
    for sm in sem_res.scalars().all():
        lookup[sm.id] = {
            "memory_type": "semantic",
            "memory_category": sm.memory_category,
            "content": sm.memory_content,
            "source_label": f"Personal knowledge ({sm.source_type})",
        }
    pref_res = await db.execute(
        select(UserPreferenceORM).where(
            UserPreferenceORM.user_id == user_id,
            UserPreferenceORM.id.in_(memory_ids),
        )
    )
    for pr in pref_res.scalars().all():
        lookup[pr.id] = {
            "memory_type": "preference",
            "memory_category": "user_preference",
            "content": f"{pr.preference_key}: {pr.preference_value}",
            "source_label": "Explicit user preference",
        }
    return lookup


@router.get("/memory-logs")
async def get_memory_logs(
    limit: int = Query(default=20, ge=1, le=100),
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> List[Dict[str, Any]]:
    res = await db.execute(
        select(MemoryRetrievalLogORM)
        .where(MemoryRetrievalLogORM.user_id == user_id)
        .order_by(desc(MemoryRetrievalLogORM.created_at))
        .limit(limit)
    )
    logs = res.scalars().all()
    all_ids: set[str] = set()
    for r in logs:
        all_ids.update(r.retrieved_memory_ids or [])
    lookup = await _resolve_memory_lookup(db, user_id, all_ids)

    return [
        {
            "id": r.id,
            "conversation_id": r.conversation_id,
            "message_id": r.message_id,
            "query_text": r.query_text,
            "retrieval_needed": r.retrieval_needed,
            "retrieved_memory_ids": r.retrieved_memory_ids,
            "retrieved_memories_detail": [
                {
                    "id": mid,
                    "memory_type": lookup[mid]["memory_type"] if mid in lookup else "deleted",
                    "memory_category": lookup[mid]["memory_category"] if mid in lookup else "unknown",
                    "content": lookup[mid]["content"] if mid in lookup else "(Memory deleted or expired)",
                    "score": (r.retrieval_scores or {}).get(mid),
                }
                for mid in (r.retrieved_memory_ids or [])
            ],
            "retrieval_scores": r.retrieval_scores,
            "retrieval_reason": r.retrieval_reason,
            "context_included": r.context_included,
            "retrieval_latency_ms": r.retrieval_latency_ms,
            "created_at": r.created_at,
        }
        for r in logs
    ]


@router.get("/recommendation-logs")
async def get_recommendation_logs(
    limit: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> List[Dict[str, Any]]:
    res = await db.execute(
        select(RecommendationEventORM)
        .where(RecommendationEventORM.user_id == user_id)
        .order_by(desc(RecommendationEventORM.created_at))
        .limit(limit)
    )
    return [
        {
            "id": ev.id,
            "conversation_id": ev.conversation_id,
            "message_id": ev.message_id,
            "trigger_reason": ev.trigger_reason,
            "preferences_snapshot": ev.preferences_snapshot,
            "recommended_therapist_ids": ev.recommended_therapist_ids,
            "ranking_scores": ev.ranking_scores,
            "recommendation_payload": ev.recommendation_payload,
            "ranking_version": ev.ranking_version,
            "created_at": ev.created_at,
        }
        for ev in res.scalars().all()
    ]


@router.get("/observability/summary")
async def observability_summary(
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    logs_res = await db.execute(
        select(ModelExecutionLogORM)
        .where(ModelExecutionLogORM.user_id == user_id)
        .order_by(desc(ModelExecutionLogORM.created_at))
        .limit(200)
    )
    logs = logs_res.scalars().all()

    mem_res = await db.execute(
        select(MemoryRetrievalLogORM)
        .where(MemoryRetrievalLogORM.user_id == user_id)
        .order_by(desc(MemoryRetrievalLogORM.created_at))
        .limit(200)
    )
    mem_logs = mem_res.scalars().all()

    total_calls = len(logs)
    total_input = sum(l.input_tokens or 0 for l in logs)
    total_output = sum(l.output_tokens or 0 for l in logs)
    avg_latency = round(sum(l.latency_ms for l in logs) / total_calls, 2) if total_calls else 0.0
    error_count = sum(1 for l in logs if l.error_status)
    fallback_count = sum(1 for l in logs if l.fallback_used)

    by_provider: Dict[str, int] = {}
    by_model: Dict[str, int] = {}
    by_agent: Dict[str, int] = {}
    for l in logs:
        by_provider[l.provider] = by_provider.get(l.provider, 0) + 1
        by_model[l.model] = by_model.get(l.model, 0) + 1
        by_agent[l.agent] = by_agent.get(l.agent, 0) + 1

    retrieval_requests = sum(1 for m in mem_logs if m.retrieval_needed)
    retrieval_hits = sum(1 for m in mem_logs if m.context_included)

    return {
        "total_calls": total_calls,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "avg_latency_ms": avg_latency,
        "error_rate": round(error_count / total_calls, 4) if total_calls else 0.0,
        "fallback_frequency": round(fallback_count / total_calls, 4) if total_calls else 0.0,
        "provider_distribution": [{"name": k, "count": v} for k, v in by_provider.items()],
        "model_distribution": [{"name": k, "count": v} for k, v in by_model.items()],
        "agent_distribution": [{"name": k, "count": v} for k, v in by_agent.items()],
        "memory_retrieval_frequency": round(retrieval_requests / len(mem_logs), 4) if mem_logs else 0.0,
        "memory_retrieval_success_rate": round(retrieval_hits / retrieval_requests, 4) if retrieval_requests else 0.0,
    }


@router.get("/therapists", response_model=List[TherapistProfile])
async def list_therapists(db: AsyncSession = Depends(get_db)) -> List[TherapistProfile]:
    await ensure_therapists_seeded(db)
    res = await db.execute(select(TherapistORM).order_by(TherapistORM.name.asc()))
    return [
        TherapistProfile(
            id=t.id,
            name=t.name,
            credentials=t.credentials,
            verification_status=t.verification_status,
            experience_years=t.experience_years,
            languages=t.languages or [],
            expertise=t.expertise or [],
            approaches=t.approaches or [],
            modalities=t.modalities or [],
            fee=t.fee,
            availability=t.availability,
            location=t.location,
            profile_description=t.profile_description,
            professional_experience=t.professional_experience,
            client_feedback_score=t.client_feedback_score,
            client_feedback_count=t.client_feedback_count,
            is_fictional_demo=t.is_fictional_demo,
        )
        for t in res.scalars().all()
    ]


@router.post("/therapists/match", response_model=TherapistMatchResponse)
async def match_therapists(
    payload: TherapistMatchRequest,
    user_id: str = Depends(resolve_user_id),
    db: AsyncSession = Depends(get_db),
) -> TherapistMatchResponse:
    return await rec_engine.recommend(db=db, req=payload, user_id=user_id, top_n=5)
