export type AgentType =
  | "lightweight_conversation"
  | "deep_listening"
  | "guided_reflection"
  | "crisis_safety";

export interface RoutingDecision {
  selected_agent: AgentType;
  provider: string;
  model: string;
  routing_reason: string;
  confidence?: number | null;
  fallback_used: boolean;
  fallback_from_provider?: string | null;
  fallback_from_model?: string | null;
  rule_type: string;
}

export interface TokenUsage {
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  usage_available: boolean;
  usage_source: string;
}

export interface RetrievedMemoryItem {
  memory_id: string;
  memory_type: "episodic" | "semantic" | "preference";
  memory_category: string;
  content: string;
  source_conversation_id?: string | null;
  source_label: string;
  similarity_score: number;
  keyword_score: number;
  recency_score: number;
  combined_score: number;
  reason: string;
  confidence: number;
  included_in_prompt: boolean;
  created_at?: string | null;
}

export interface MemoryRetrievalSummary {
  retrieval_needed: boolean;
  retrieval_reason: string;
  memories_retrieved_count: number;
  memories_included_count: number;
  retrieval_latency_ms: number;
  memories: RetrievedMemoryItem[];
}

export interface ExecutionMetadata {
  agent: AgentType;
  provider: string;
  model: string;
  routing_decision: RoutingDecision;
  token_usage: TokenUsage;
  model_latency_ms: number;
  memory_retrieval_latency_ms: number;
  total_request_latency_ms: number;
  fallback_used: boolean;
  error_status?: string | null;
  simulation_mode: boolean;
  safety_triggered: boolean;
}

export interface TherapistRecommendationLog {
  triggered: boolean;
  trigger_reason: string;
  severity_level: "crisis" | "high_distress" | "explicit_request";
  matched_signals: string[];
  concerns_synthesized: string;
  applied_preferences: Record<string, unknown>;
  constraints_relaxed: string[];
  candidates_evaluated: number;
  eligible_candidates: number;
  filtered_out_reasons: Record<string, number>;
  selection_rationale: string;
  runner_up_comparison?: string | null;
  ranking_version: string;
  event_id?: string | null;
  timestamp?: string | null;
}

export interface ChatTherapistRecommendation {
  disclaimer: string;
  recommendation: TherapistRecommendation;
  log: TherapistRecommendationLog;
}

export interface ChatResponse {
  conversation_id: string;
  message_id: string;
  response: string;
  structured_extraction?: {
    structured_summary?: string;
    explicit_concerns?: string[];
    themes?: string[];
    follow_up_questions?: string[];
  } | null;
  execution: ExecutionMetadata;
  memory_retrieval: MemoryRetrievalSummary;
  therapist_recommendation?: ChatTherapistRecommendation | null;
  conversation_state: Record<string, unknown>;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  user_id: string;
  title: string;
  active_agent: string;
  conversation_state: Record<string, unknown>;
  summary_generated: boolean;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface MessageItem {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  selected_agent?: string | null;
  selected_provider?: string | null;
  selected_model?: string | null;
  routing_reason?: string | null;
  routing_confidence?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  total_tokens?: number | null;
  latency_ms?: number | null;
  memory_retrieval_latency_ms?: number | null;
  total_request_latency_ms?: number | null;
  memory_retrieved: boolean;
  memory_included: boolean;
  fallback_used: boolean;
  fallback_from_provider?: string | null;
  error_status?: string | null;
  simulation_mode?: boolean;
  safety_triggered?: boolean;
  memory_retrieval?: MemoryRetrievalSummary | null;
  therapist_recommendation?: ChatTherapistRecommendation | null;
  created_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: MessageItem[];
}

export interface TherapistProfile {
  id: string;
  name: string;
  credentials: string;
  verification_status: string;
  experience_years: number;
  languages: string[];
  expertise: string[];
  approaches: string[];
  modalities: string[];
  fee: number;
  availability: string;
  location: string;
  profile_description: string;
  professional_experience: string;
  client_feedback_score?: number | null;
  client_feedback_count: number;
  is_fictional_demo: boolean;
}

export interface TherapistRecommendation {
  rank: number;
  therapist: TherapistProfile;
  compatibility_score: number;
  feature_breakdown: {
    expertise_score: number;
    approach_score: number;
    language_score: number;
    availability_score: number;
    budget_modality_score: number;
    feedback_score: number;
    semantic_similarity: number;
  };
  matching_expertise: string[];
  matching_approaches: string[];
  language_match: string;
  budget_match: string;
  availability_match: string;
  explanation: string;
  mismatches_or_gaps: string[];
}

export interface TherapistMatchResponse {
  disclaimer: string;
  total_candidates_evaluated: number;
  eligible_candidates_count: number;
  filtered_out_reasons: Record<string, number>;
  ranking_version: string;
  recommendations: TherapistRecommendation[];
}
