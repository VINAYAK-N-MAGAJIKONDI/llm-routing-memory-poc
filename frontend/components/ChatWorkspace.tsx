"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  Bot,
  Brain,
  ChevronDown,
  ChevronUp,
  Database,
  History,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import TherapistMatchCard from "@/components/TherapistMatchCard";
import { api } from "@/services/api";
import {
  ChatResponse,
  ChatTherapistRecommendation,
  ConversationSummary,
  MemoryRetrievalSummary,
  MessageItem,
} from "@/types/mindcare";

interface Props {
  userId: string;
}

interface UiMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  created_at: string;
  execution?: ChatResponse["execution"];
  memory_retrieval?: MemoryRetrievalSummary;
  structured_extraction?: ChatResponse["structured_extraction"];
  therapist_recommendation?: ChatTherapistRecommendation | null;
}

function cleanMessageContent(content: string): string {
  if (!content) return "";
  if (content.includes("```json") || content.includes('"conversational_response"') || content.includes('"structured_summary"')) {
    let cleaned = content.replace(/```(?:json)?\s*\{[\s\S]*?\}\s*```/gi, "").trim();
    cleaned = cleaned.replace(/```json[\s\S]*?```/gi, "").trim();
    cleaned = cleaned.replace(/(?:\n|^)(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$/i, "").trim();
    if (cleaned.startsWith("{") && cleaned.endsWith("}")) {
      try {
        const parsed = JSON.parse(cleaned);
        if (parsed.conversational_response) return parsed.conversational_response;
      } catch {}
    }
    // Strip unfenced / broken JSON payloads
    const keys = ['"conversational_response"', '"structured_summary"', '"explicit_concerns"'];
    for (const key of keys) {
      const pos = cleaned.indexOf(key);
      if (pos !== -1) {
        const bracePos = cleaned.lastIndexOf("{", pos);
        if (bracePos !== -1) {
          cleaned = cleaned.slice(0, bracePos).trim();
          cleaned = cleaned.replace(/(?:\n|^)(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$/i, "").trim();
          break;
        }
      }
    }
    if (cleaned) return cleaned;
  }
  return content;
}

function MarkdownMessage({ content, isUser }: { content: string; isUser: boolean }) {
  const cleaned = cleanMessageContent(content);
  if (!cleaned.trim()) {
    return (
      <p className="text-sm italic opacity-60">
        [No text content returned by this legacy turn — inspect Technical Details below.]
      </p>
    );
  }

  if (isUser) {
    return <p className="text-sm whitespace-pre-wrap leading-relaxed">{cleaned}</p>;
  }

  return (
    <div className="text-sm leading-relaxed text-slate-800 break-words">
      <ReactMarkdown
        components={{
          p: ({ children }) => <p className="mb-2 last:mb-0 leading-relaxed">{children}</p>,
          strong: ({ children }) => <strong className="font-semibold text-slate-900">{children}</strong>,
          em: ({ children }) => <em className="italic text-slate-800">{children}</em>,
          ul: ({ children }) => <ul className="list-disc pl-5 my-2 space-y-1">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal pl-5 my-2 space-y-1">{children}</ol>,
          li: ({ children }) => <li className="leading-relaxed pl-0.5">{children}</li>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-3 border-emerald-500 pl-3 italic text-slate-700 my-2 bg-emerald-50/40 py-1 rounded-r">
              {children}
            </blockquote>
          ),
          code: ({ children }) => (
            <code className="bg-slate-100 text-slate-800 px-1.5 py-0.5 rounded text-xs font-mono">
              {children}
            </code>
          ),
          h1: ({ children }) => <h1 className="text-base font-bold text-slate-900 my-2">{children}</h1>,
          h2: ({ children }) => <h2 className="text-sm font-bold text-slate-900 my-1.5">{children}</h2>,
          h3: ({ children }) => <h3 className="text-sm font-semibold text-slate-900 my-1">{children}</h3>,
        }}
      >
        {cleaned}
      </ReactMarkdown>
    </div>
  );
}

export default function ChatWorkspace({ userId }: Props) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [consentMemory, setConsentMemory] = useState(true);
  const [expandedPanels, setExpandedPanels] = useState<Record<string, boolean>>({});
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const loadConversations = useCallback(async () => {
    try {
      const list = await api.listConversations(userId);
      setConversations(list);
    } catch {
      // Backend might be waking up
    }
  }, [userId]);

  useEffect(() => {
    let active = true;
    api
      .listConversations(userId)
      .then((list) => {
        if (active) setConversations(list);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [userId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const selectConversation = async (id: string) => {
    setActiveConvId(id);
    setStatusNote(null);
    try {
      const detail = await api.getConversation(userId, id);
      setMessages(
        detail.messages.map((m: MessageItem) => {
          const agent = (m.selected_agent || "lightweight_conversation") as ChatResponse["execution"]["agent"];
          const provider = m.selected_provider || "vercel_ai_gateway";
          const model = m.selected_model || "unknown";
          const hasUsage = m.total_tokens !== null && m.total_tokens !== undefined;
          const execution: ChatResponse["execution"] | undefined =
            m.role === "assistant" && m.selected_provider
              ? {
                  agent,
                  provider,
                  model,
                  routing_decision: {
                    selected_agent: agent,
                    provider,
                    model,
                    routing_reason: m.routing_reason || "Persisted execution trace",
                    confidence: m.routing_confidence ?? null,
                    fallback_used: m.fallback_used,
                    fallback_from_provider: m.fallback_from_provider ?? null,
                    rule_type: m.safety_triggered ? "safety" : "classifier",
                  },
                  token_usage: {
                    input_tokens: m.input_tokens ?? null,
                    output_tokens: m.output_tokens ?? null,
                    total_tokens: m.total_tokens ?? null,
                    usage_available: hasUsage,
                    usage_source: hasUsage ? "persisted" : "unavailable",
                  },
                  model_latency_ms: m.latency_ms ?? 0,
                  memory_retrieval_latency_ms: m.memory_retrieval_latency_ms ?? 0,
                  total_request_latency_ms: m.total_request_latency_ms ?? m.latency_ms ?? 0,
                  fallback_used: m.fallback_used,
                  error_status: m.error_status ?? null,
                  simulation_mode: Boolean(m.simulation_mode),
                  safety_triggered: Boolean(m.safety_triggered),
                }
              : undefined;

          return {
            id: m.id,
            role: m.role,
            content: m.content,
            created_at: m.created_at,
            execution,
            memory_retrieval: m.memory_retrieval ?? undefined,
            therapist_recommendation: m.therapist_recommendation ?? null,
          };
        })
      );
    } catch (e) {
      setStatusNote(e instanceof Error ? e.message : "Failed to load conversation");
    }
  };

  const handleNewConversation = () => {
    setActiveConvId(null);
    setMessages([]);
    setStatusNote(null);
  };

  const handleSummarize = async () => {
    if (!activeConvId) return;
    try {
      const res = await api.summarizeConversation(userId, activeConvId);
      setStatusNote(`Episodic summary created: "${res.summary.slice(0, 90)}..."`);
      loadConversations();
    } catch (e) {
      setStatusNote(e instanceof Error ? e.message : "Failed to summarize");
    }
  };

  const handleSend = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    const tempUserMsg: UiMessage = {
      id: `temp-${Date.now()}`,
      role: "user",
      content: trimmed,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, tempUserMsg]);
    setInput("");
    setLoading(true);
    setStatusNote(null);

    try {
      const res = await api.sendChat(userId, {
        message: trimmed,
        conversation_id: activeConvId,
        consent_to_memory: consentMemory,
      });
      if (!activeConvId) {
        setActiveConvId(res.conversation_id);
      }
      const assistantMsg: UiMessage = {
        id: res.message_id,
        role: "assistant",
        content: res.response,
        created_at: res.created_at,
        execution: res.execution,
        memory_retrieval: res.memory_retrieval,
        structured_extraction: res.structured_extraction,
        therapist_recommendation: res.therapist_recommendation ?? null,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setExpandedPanels((prev) => ({ ...prev, [res.message_id]: true }));
      loadConversations();
    } catch (err) {
      setStatusNote(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  };

  const togglePanel = (id: string) => {
    setExpandedPanels((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const quickPrompts = [
    "Hi",
    "Today was exhausting. I have three exams coming up and I feel overwhelmed by the fear of disappointing my family.",
    "Can we do a guided CBT reflection exercise?",
    "I'm having severe panic attacks, I can't breathe and I feel completely hopeless.",
  ];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 h-[calc(100vh-140px)] min-h-[600px]">
      {/* Sidebar: Conversations */}
      <aside className="lg:col-span-3 bg-white border border-emerald-900/10 rounded-2xl p-4 flex flex-col shadow-sm">
        <button
          onClick={handleNewConversation}
          className="w-full flex items-center justify-center gap-2 bg-emerald-700 hover:bg-emerald-800 text-white font-medium py-2.5 px-4 rounded-xl transition cursor-pointer"
        >
          <MessageSquarePlus className="w-4 h-4" />
          New Conversation
        </button>

        <div className="mt-4 flex items-center justify-between text-xs text-slate-600 bg-emerald-50/70 p-2.5 rounded-lg border border-emerald-200/60">
          <span className="font-medium">Memory Consent</span>
          <input
            type="checkbox"
            checked={consentMemory}
            onChange={(e) => setConsentMemory(e.target.checked)}
            className="accent-emerald-700 h-4 w-4 cursor-pointer"
          />
        </div>

        <div className="mt-4 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
          <History className="w-3.5 h-3.5" />
          Conversation History
        </div>

        <div className="mt-2 flex-1 overflow-y-auto space-y-1.5 pr-1">
          {conversations.length === 0 ? (
            <p className="text-xs text-slate-400 py-4 text-center">No conversations yet.</p>
          ) : (
            conversations.map((c) => (
              <button
                key={c.id}
                onClick={() => selectConversation(c.id)}
                className={`w-full text-left p-2.5 rounded-xl border text-xs transition cursor-pointer ${
                  activeConvId === c.id
                    ? "bg-emerald-50 border-emerald-500 text-slate-900"
                    : "bg-white border-slate-100 hover:bg-slate-50 text-slate-700"
                }`}
              >
                <div className="font-medium truncate">{c.title}</div>
                <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500">
                  <span>{c.active_agent.replace("_", " ")}</span>
                  <span>{c.message_count} msgs</span>
                </div>
              </button>
            ))
          )}
        </div>

        {activeConvId && (
          <button
            onClick={handleSummarize}
            className="mt-3 w-full text-xs font-medium py-2 px-3 rounded-xl border border-emerald-700/30 text-emerald-800 hover:bg-emerald-50 transition cursor-pointer"
          >
            Generate Episodic Summary
          </button>
        )}
      </aside>

      {/* Main Chat Panel */}
      <section className="lg:col-span-9 bg-white border border-emerald-900/10 rounded-2xl flex flex-col shadow-sm overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2 bg-emerald-50/40">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-emerald-700 text-white flex items-center justify-center">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Conversational Routing Workspace</h2>
              <p className="text-xs text-slate-500">
                3-Model Routing via Vercel AI Gateway + Multi-Layer Semantic Memory
              </p>
            </div>
          </div>
          {statusNote && (
            <span className="text-xs bg-emerald-100 text-emerald-900 px-2.5 py-1 rounded-full">
              {statusNote}
            </span>
          )}
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 bg-[#F8FAF9]">
          {messages.length === 0 && (
            <div className="max-w-2xl mx-auto mt-8 text-center space-y-4">
              <h3 className="text-lg font-semibold text-slate-800">
                Test Three-Model Routing & Persistent Memory
              </h3>
              <p className="text-sm text-slate-600">
                Try a greeting, a long personal narrative, a guided CBT reflection, or test critical-situation therapist matching.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left">
                {quickPrompts.map((p, idx) => (
                  <button
                    key={idx}
                    onClick={() => setInput(p)}
                    className="p-3 rounded-xl bg-white border border-emerald-900/10 hover:border-emerald-600 text-xs text-slate-700 transition cursor-pointer shadow-xs"
                  >
                    &ldquo;{p}&rdquo;
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => {
            const isUser = m.role === "user";
            const exec = m.execution;
            const mem = m.memory_retrieval;
            const isOpen = !!expandedPanels[m.id];

            const agent = exec?.agent;
            const provider = exec?.provider;
            const model = exec?.model;

            return (
              <div key={m.id} className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 shadow-xs ${
                    isUser
                      ? "bg-slate-800 text-white"
                      : exec?.safety_triggered
                      ? "bg-amber-50 border border-amber-300 text-slate-900"
                      : "bg-white border border-emerald-900/10 text-slate-800"
                  }`}
                >
                  <div className="flex items-center justify-between gap-4 mb-1">
                    <span className="text-[11px] font-semibold uppercase tracking-wide opacity-75 flex items-center gap-1">
                      {isUser ? "You" : exec?.safety_triggered ? <><ShieldAlert className="w-3.5 h-3.5 text-amber-700" /> Safety System</> : <><Bot className="w-3.5 h-3.5 text-emerald-700" /> Assistant</>}
                    </span>
                    <span className="text-[10px] opacity-60">
                      {new Date(m.created_at).toLocaleTimeString()}
                    </span>
                  </div>

                  <MarkdownMessage content={m.content} isUser={isUser} />

                  {/* Single Best Therapist Recommendation + Why-Log on Critical Situations */}
                  {!isUser && m.therapist_recommendation && (
                    <TherapistMatchCard bundle={m.therapist_recommendation} />
                  )}

                  {/* Assistant Technical & Memory Panels */}
                  {!isUser && exec && (
                    <div className="mt-3 pt-2.5 border-t border-slate-100 space-y-2">
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-900 font-medium">
                          {agent}
                        </span>
                        <span className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 font-mono">
                          {provider}: {model}
                        </span>
                        {exec?.simulation_mode && (
                          <span className="px-2 py-0.5 rounded-full bg-amber-100 text-amber-900 font-medium">
                            Simulation Mode
                          </span>
                        )}
                        {exec?.fallback_used && (
                          <span className="px-2 py-0.5 rounded-full bg-rose-100 text-rose-900 font-medium">
                            Fallback Used
                          </span>
                        )}
                        <button
                          onClick={() => togglePanel(m.id)}
                          className="ml-auto flex items-center gap-1 text-emerald-800 hover:underline font-medium cursor-pointer"
                        >
                          Technical Details
                          {isOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                        </button>
                      </div>

                      {isOpen && exec && (
                        <div className="space-y-2.5 pt-1">
                          {/* Execution Metadata */}
                          <div className="bg-slate-50 border border-slate-200/80 rounded-xl p-3 text-xs grid grid-cols-2 sm:grid-cols-3 gap-2">
                            <div>
                              <span className="text-slate-500 block">Provider</span>
                              <span className="font-semibold text-slate-800">{exec.provider}</span>
                            </div>
                            <div>
                              <span className="text-slate-500 block">Exact Model ID</span>
                              <span className="font-mono text-slate-800 break-all">{exec.model}</span>
                            </div>
                            <div>
                              <span className="text-slate-500 block">Agent</span>
                              <span className="font-semibold text-slate-800">{exec.agent}</span>
                            </div>
                            <div>
                              <span className="text-slate-500 block">Input / Output / Total Tokens</span>
                              <span className="font-mono text-slate-800">
                                {exec.token_usage.usage_available
                                  ? `${exec.token_usage.input_tokens ?? "?"} / ${exec.token_usage.output_tokens ?? "?"} / ${exec.token_usage.total_tokens ?? "?"}`
                                  : "Unavailable"}
                              </span>
                            </div>
                            <div>
                              <span className="text-slate-500 block">Latencies (Model / Mem / Total)</span>
                              <span className="font-mono text-slate-800">
                                {exec.model_latency_ms}ms / {exec.memory_retrieval_latency_ms}ms / {exec.total_request_latency_ms}ms
                              </span>
                            </div>
                            <div>
                              <span className="text-slate-500 block">Fallback / Confidence</span>
                              <span className="font-mono text-slate-800">
                                {exec.fallback_used ? "Yes" : "No"} ({exec.routing_decision.confidence ?? "N/A"})
                              </span>
                            </div>
                            <div className="col-span-2 sm:col-span-3">
                              <span className="text-slate-500 block">Routing Reason</span>
                              <span className="text-slate-800">{exec.routing_decision.routing_reason}</span>
                            </div>
                          </div>

                          {/* Memory Retrieval Panel */}
                          {mem && (
                            <div
                              className={`rounded-xl p-3 text-xs border ${
                                mem.memories_retrieved_count > 0
                                  ? "bg-emerald-50/70 border-emerald-300"
                                  : "bg-slate-50 border-slate-200"
                              }`}
                            >
                              <div className="flex items-center justify-between font-semibold text-slate-800 mb-1">
                                <span className="flex items-center gap-1.5">
                                  <Database className="w-3.5 h-3.5 text-emerald-700" />
                                  {mem.memories_retrieved_count > 0
                                    ? `MEMORY RETRIEVED (${mem.memories_retrieved_count} items, ${mem.memories_included_count} included in prompt)`
                                    : "MEMORY STATUS"}
                                </span>
                                <span className="font-mono text-[11px] text-slate-500">
                                  {mem.retrieval_latency_ms}ms
                                </span>
                              </div>
                              <p className="text-slate-600 mb-2">{mem.retrieval_reason}</p>
                              {mem.memories.length > 0 && (
                                <div className="space-y-1.5">
                                  {mem.memories.map((item) => (
                                    <div
                                      key={item.memory_id}
                                      className="bg-white rounded-lg p-2 border border-emerald-200/80"
                                    >
                                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
                                        <span className="font-semibold text-emerald-800 uppercase">
                                          {item.memory_type} • {item.memory_category}
                                        </span>
                                        <span className="font-mono">
                                          sim={item.similarity_score} | score={item.combined_score} | id={item.memory_id.slice(0, 8)}
                                        </span>
                                      </div>
                                      <p className="text-slate-800 mt-1">{item.content}</p>
                                      <p className="text-[11px] text-slate-500 mt-0.5">
                                        Source: {item.source_label} • Included in prompt: {item.included_in_prompt ? "Yes" : "No"}
                                      </p>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}

                          {/* Deep Listening Structured Extraction */}
                          {m.structured_extraction && (
                            <div className="bg-teal-50/60 border border-teal-200 rounded-xl p-3 text-xs">
                              <div className="font-semibold text-teal-900 flex items-center gap-1.5 mb-1">
                                <Brain className="w-3.5 h-3.5" />
                                Deep Listening Structured Extraction
                              </div>
                              {m.structured_extraction.structured_summary && (
                                <p className="text-slate-700 mb-1">
                                  <strong>Summary:</strong> {m.structured_extraction.structured_summary}
                                </p>
                              )}
                              {m.structured_extraction.themes && m.structured_extraction.themes.length > 0 && (
                                <div className="flex flex-wrap gap-1 mt-1">
                                  {m.structured_extraction.themes.map((t, i) => (
                                    <span key={i} className="px-2 py-0.5 bg-teal-100 text-teal-900 rounded-full text-[11px]">
                                      {t}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })}

          {loading && (
            <div className="flex justify-start">
              <div className="bg-white border border-emerald-900/10 rounded-2xl px-4 py-3 text-xs text-slate-500 animate-pulse">
                Routing model and generating response...
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input */}
        <form onSubmit={handleSend} className="p-3.5 bg-white border-t border-slate-100 flex gap-2.5">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Send a message to test routing, memory retrieval, or critical care matching..."
            className="flex-1 px-4 py-2.5 rounded-xl border border-slate-200 bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-emerald-600"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="bg-emerald-700 hover:bg-emerald-800 disabled:opacity-50 text-white px-5 py-2.5 rounded-xl text-sm font-medium flex items-center gap-2 transition cursor-pointer"
          >
            <Send className="w-4 h-4" />
            Send
          </button>
        </form>
      </section>
    </div>
  );
}
