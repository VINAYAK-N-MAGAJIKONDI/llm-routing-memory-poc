from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


AgentType = Literal[
    "lightweight_conversation",
    "deep_listening",
    "guided_reflection",
    "crisis_safety",
]

ProviderType = Literal["vercel_ai_gateway", "safety_system"]



class RoutingDecision(BaseModel):
    selected_agent: AgentType
    provider: ProviderType
    model: str
    routing_reason: str
    confidence: Optional[float] = None
    fallback_used: bool = False
    fallback_from_provider: Optional[str] = None
    fallback_from_model: Optional[str] = None
    rule_type: str = "classifier"  # deterministic, state_continuation, classifier, safety


class TokenUsage(BaseModel):
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    usage_available: bool = True
    usage_source: str = "provider_api"  # provider_api, unavailable, simulated


class RetrievedMemoryItem(BaseModel):
    memory_id: str
    memory_type: Literal["episodic", "semantic", "preference"]
    memory_category: str
    content: str
    source_conversation_id: Optional[str] = None
    source_label: str
    similarity_score: float
    keyword_score: float
    recency_score: float
    combined_score: float
    reason: str
    confidence: float = 0.9
    included_in_prompt: bool = True
    created_at: Optional[datetime] = None


class MemoryRetrievalSummary(BaseModel):
    retrieval_needed: bool
    retrieval_reason: str
    memories_retrieved_count: int
    memories_included_count: int
    retrieval_latency_ms: float
    memories: List[RetrievedMemoryItem] = Field(default_factory=list)


class ExecutionMetadata(BaseModel):
    agent: AgentType
    provider: ProviderType
    model: str
    routing_decision: RoutingDecision
    token_usage: TokenUsage
    model_latency_ms: float
    memory_retrieval_latency_ms: float
    total_request_latency_ms: float
    fallback_used: bool = False
    error_status: Optional[str] = None
    simulation_mode: bool = False
    safety_triggered: bool = False


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=6000)
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None
    consent_to_memory: bool = True
    include_debug: bool = True


class TherapistRecommendationLog(BaseModel):
    triggered: bool = True
    trigger_reason: str
    severity_level: Literal["crisis", "high_distress", "explicit_request"]
    matched_signals: List[str] = Field(default_factory=list)
    concerns_synthesized: str
    applied_preferences: Dict[str, Any] = Field(default_factory=dict)
    constraints_relaxed: List[str] = Field(default_factory=list)
    candidates_evaluated: int
    eligible_candidates: int
    filtered_out_reasons: Dict[str, int] = Field(default_factory=dict)
    selection_rationale: str
    runner_up_comparison: Optional[str] = None
    ranking_version: str = "v1.0"
    event_id: Optional[str] = None
    timestamp: Optional[datetime] = None


class ChatTherapistRecommendation(BaseModel):
    disclaimer: str
    recommendation: "TherapistRecommendation"
    log: TherapistRecommendationLog


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    response: str
    structured_extraction: Optional[Dict[str, Any]] = None
    execution: ExecutionMetadata
    memory_retrieval: MemoryRetrievalSummary
    therapist_recommendation: Optional[ChatTherapistRecommendation] = None
    conversation_state: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ConversationCreate(BaseModel):
    title: Optional[str] = "New Conversation"
    user_id: Optional[str] = None


class ConversationSummary(BaseModel):
    id: str
    user_id: str
    title: str
    active_agent: str
    conversation_state: Dict[str, Any] = Field(default_factory=dict)
    summary_generated: bool = False
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class MessageItem(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    selected_agent: Optional[str] = None
    selected_provider: Optional[str] = None
    selected_model: Optional[str] = None
    routing_reason: Optional[str] = None
    routing_confidence: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    latency_ms: Optional[float] = None
    memory_retrieval_latency_ms: Optional[float] = None
    total_request_latency_ms: Optional[float] = None
    memory_retrieved: bool = False
    memory_included: bool = False
    fallback_used: bool = False
    fallback_from_provider: Optional[str] = None
    error_status: Optional[str] = None
    simulation_mode: bool = False
    safety_triggered: bool = False
    memory_retrieval: Optional[MemoryRetrievalSummary] = None
    therapist_recommendation: Optional[ChatTherapistRecommendation] = None
    created_at: datetime


class ConversationDetail(ConversationSummary):
    messages: List[MessageItem] = Field(default_factory=list)


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    user_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)
    memory_types: Optional[List[Literal["episodic", "semantic", "preference"]]] = None


class PreferenceUpdateRequest(BaseModel):
    user_id: Optional[str] = None
    preferences: Dict[str, Any]


class TherapistMatchRequest(BaseModel):
    user_id: Optional[str] = None
    concerns: str = Field(..., min_length=2, max_length=2000)
    preferred_language: Optional[str] = None
    max_budget: Optional[float] = Field(default=None, ge=0)
    preferred_modality: Optional[Literal["online", "in-person", "hybrid"]] = None
    location: Optional[str] = None
    preferred_approach: Optional[str] = None
    preferred_availability: Optional[str] = None
    require_verified: bool = False  # Demo dataset is marked fictional_demo_unverified


class TherapistProfile(BaseModel):
    id: str
    name: str
    credentials: str
    verification_status: str
    experience_years: int
    languages: List[str]
    expertise: List[str]
    approaches: List[str]
    modalities: List[str]
    fee: float
    availability: str
    location: str
    profile_description: str
    professional_experience: str
    client_feedback_score: Optional[float] = None
    client_feedback_count: int = 0
    is_fictional_demo: bool = True


class FeatureBreakdown(BaseModel):
    expertise_score: float
    approach_score: float
    language_score: float
    availability_score: float
    budget_modality_score: float
    feedback_score: float
    semantic_similarity: float


class TherapistRecommendation(BaseModel):
    rank: int
    therapist: TherapistProfile
    compatibility_score: float
    feature_breakdown: FeatureBreakdown
    matching_expertise: List[str]
    matching_approaches: List[str]
    language_match: str
    budget_match: str
    availability_match: str
    explanation: str
    mismatches_or_gaps: List[str] = Field(default_factory=list)


class TherapistMatchResponse(BaseModel):
    disclaimer: str
    total_candidates_evaluated: int
    eligible_candidates_count: int
    filtered_out_reasons: Dict[str, int]
    ranking_version: str
    recommendations: List[TherapistRecommendation]


ChatTherapistRecommendation.model_rebuild()
