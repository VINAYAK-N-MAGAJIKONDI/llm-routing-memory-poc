import {
  ChatResponse,
  ChatTherapistRecommendation,
  ConversationDetail,
  ConversationSummary,
  TherapistMatchResponse,
  TherapistProfile,
} from "@/types/mindcare";

function getApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
  if (configured !== undefined && configured !== "") {
    return configured;
  }
  if (typeof window !== "undefined") {
    const h = window.location.hostname;
    if (h !== "localhost" && h !== "127.0.0.1") {
      return "";
    }
  }
  return "http://localhost:8000";
}

function headers(userId: string) {
  return {
    "Content-Type": "application/json",
    "X-User-Id": userId,
  };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBase()}/api/v1${path}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json();
}

export const api = {
  health: () => request<{
    status: string;
    database: string;
    embedding_provider: string;
    embedding_model: string;
    providers: Array<{ provider: string; model: string; status: string }>;
  }>("/health"),

  sendChat: (
    userId: string,
    payload: { message: string; conversation_id?: string | null; consent_to_memory?: boolean }
  ) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      headers: headers(userId),
      body: JSON.stringify(payload),
    }),

  listConversations: (userId: string) =>
    request<ConversationSummary[]>("/conversations", { headers: headers(userId) }),

  createConversation: (userId: string, title = "New Conversation") =>
    request<ConversationSummary>("/conversations", {
      method: "POST",
      headers: headers(userId),
      body: JSON.stringify({ title }),
    }),

  getConversation: (userId: string, id: string) =>
    request<ConversationDetail>(`/conversations/${id}`, { headers: headers(userId) }),

  summarizeConversation: (userId: string, id: string) =>
    request<{ id: string; summary: string; topics: string[] }>(
      `/conversations/${id}/summarize`,
      { method: "POST", headers: headers(userId) }
    ),

  listMemories: (userId: string) =>
    request<{
      episodic: Array<{
        id: string;
        conversation_id: string | null;
        summary: string;
        topics: string[];
        consent_status: string;
        created_at: string;
      }>;
      semantic: Array<{
        id: string;
        memory_content: string;
        memory_category: string;
        source_type: string;
        source_conversation_id: string | null;
        confidence: number;
        consent_status: string;
        created_at: string;
        last_accessed_at?: string | null;
      }>;
      preferences: Array<{
        id: string;
        preference_key: string;
        preference_value: unknown;
        updated_at: string;
      }>;
    }>("/memories", { headers: headers(userId) }),

  searchMemories: (userId: string, query: string, top_k = 5) =>
    request<{
      retrieval_needed: boolean;
      retrieval_reason: string;
      memories_retrieved_count: number;
      memories: Array<{
        memory_id: string;
        memory_type: string;
        content: string;
        similarity_score: number;
        combined_score: number;
        source_label: string;
      }>;
    }>("/memories/search", {
      method: "POST",
      headers: headers(userId),
      body: JSON.stringify({ query, top_k }),
    }),

  deleteMemory: (userId: string, memoryId: string) =>
    request<{ deleted: boolean; id: string }>(`/memories/${memoryId}`, {
      method: "DELETE",
      headers: headers(userId),
    }),

  updatePreferences: (userId: string, preferences: Record<string, unknown>) =>
    request<{ updated: string[] }>("/preferences", {
      method: "PUT",
      headers: headers(userId),
      body: JSON.stringify({ preferences }),
    }),

  getModelLogs: (
    userId: string,
    filters?: { provider?: string; agent?: string; has_error?: boolean }
  ) => {
    const params = new URLSearchParams();
    if (filters?.provider) params.set("provider", filters.provider);
    if (filters?.agent) params.set("agent", filters.agent);
    if (filters?.has_error !== undefined) params.set("has_error", String(filters.has_error));
    const q = params.toString() ? `?${params.toString()}` : "";
    return request<
      Array<{
        id: string;
        agent: string;
        provider: string;
        model: string;
        routing_reason: string;
        routing_confidence: number | null;
        input_tokens: number | null;
        output_tokens: number | null;
        total_tokens: number | null;
        latency_ms: number;
        memory_retrieval_latency_ms: number;
        total_request_latency_ms: number;
        fallback_used: boolean;
        fallback_from_provider: string | null;
        error_status: string | null;
        simulation_mode: boolean;
        created_at: string;
      }>
    >(`/model-logs${q}`, { headers: headers(userId) });
  },

  getMemoryLogs: (userId: string) =>
    request<
      Array<{
        id: string;
        query_text: string;
        retrieval_needed: boolean;
        retrieved_memory_ids: string[];
        retrieved_memories_detail?: Array<{
          id: string;
          memory_type: string;
          memory_category: string;
          content: string;
          score?: number | null;
        }>;
        retrieval_scores: Record<string, number>;
        retrieval_reason: string;
        context_included: boolean;
        retrieval_latency_ms: number;
        created_at: string;
      }>
    >("/memory-logs", { headers: headers(userId) }),

  getRecommendationLogs: (userId: string) =>
    request<
      Array<{
        id: string;
        conversation_id: string | null;
        message_id: string | null;
        trigger_reason: string | null;
        preferences_snapshot: Record<string, unknown>;
        recommended_therapist_ids: string[];
        ranking_scores: Array<{
          therapist_id: string;
          therapist_name?: string;
          score: number;
        }>;
        recommendation_payload?: ChatTherapistRecommendation | null;
        ranking_version: string;
        created_at: string;
      }>
    >("/recommendation-logs", { headers: headers(userId) }),

  getObservabilitySummary: (userId: string) =>
    request<{
      total_calls: number;
      total_input_tokens: number;
      total_output_tokens: number;
      avg_latency_ms: number;
      error_rate: number;
      fallback_frequency: number;
      provider_distribution: Array<{ name: string; count: number }>;
      model_distribution: Array<{ name: string; count: number }>;
      agent_distribution: Array<{ name: string; count: number }>;
      memory_retrieval_frequency: number;
      memory_retrieval_success_rate: number;
    }>("/observability/summary", { headers: headers(userId) }),

  listTherapists: () => request<TherapistProfile[]>("/therapists"),

  matchTherapists: (
    userId: string,
    payload: {
      concerns: string;
      preferred_language?: string;
      max_budget?: number;
      preferred_modality?: "online" | "in-person" | "hybrid";
      location?: string;
      preferred_approach?: string;
      preferred_availability?: string;
    }
  ) =>
    request<TherapistMatchResponse>("/therapists/match", {
      method: "POST",
      headers: headers(userId),
      body: JSON.stringify(payload),
    }),
};
