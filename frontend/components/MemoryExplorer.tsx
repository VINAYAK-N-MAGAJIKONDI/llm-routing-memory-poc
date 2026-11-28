"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Database, RefreshCw, Search, Trash2 } from "lucide-react";
import { api } from "@/services/api";
import { ConversationSummary } from "@/types/mindcare";

interface Props {
  userId: string;
}

type TabKey =
  | "working"
  | "conversations"
  | "episodic"
  | "semantic"
  | "preferences"
  | "logs";

export default function MemoryExplorer({ userId }: Props) {
  const [tab, setTab] = useState<TabKey>("episodic");
  const [memories, setMemories] = useState<Awaited<ReturnType<typeof api.listMemories>> | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [retrievalLogs, setRetrievalLogs] = useState<Awaited<ReturnType<typeof api.getMemoryLogs>>>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<Awaited<ReturnType<typeof api.searchMemories>> | null>(null);
  const [prefKey, setPrefKey] = useState("preferred_language");
  const [prefVal, setPrefVal] = useState("English");
  const [loading, setLoading] = useState(true);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [m, c, l] = await Promise.all([
        api.listMemories(userId),
        api.listConversations(userId),
        api.getMemoryLogs(userId),
      ]);
      setMemories(m);
      setConversations(c);
      setRetrievalLogs(l);
    } finally {
      setLoading(false);
    }
  }, [userId]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      api.listMemories(userId),
      api.listConversations(userId),
      api.getMemoryLogs(userId),
    ])
      .then(([m, c, l]) => {
        if (!active) return;
        setMemories(m);
        setConversations(c);
        setRetrievalLogs(l);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [userId]);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    const res = await api.searchMemories(userId, searchQuery.trim());
    setSearchResults(res);
  };

  const handleDelete = async (id: string) => {
    await api.deleteMemory(userId, id);
    await loadAll();
  };

  const handleSavePref = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prefKey.trim()) return;
    await api.updatePreferences(userId, { [prefKey.trim()]: prefVal.trim() });
    await loadAll();
  };

  const handleRebuildSummary = async (convId: string) => {
    await api.summarizeConversation(userId, convId);
    await loadAll();
  };

  const tabs: Array<{ key: TabKey; label: string }> = [
    { key: "working", label: "Working Memory" },
    { key: "conversations", label: "Conversation History" },
    { key: "episodic", label: "Episodic Memory" },
    { key: "semantic", label: "Semantic Memory" },
    { key: "preferences", label: "User Preferences" },
    { key: "logs", label: "Retrieval Logs" },
  ];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
            <Database className="w-5 h-5 text-emerald-700" />
            Multi-Layer Memory Explorer
          </h2>
          <p className="text-xs text-slate-500">
            Inspect working state, episodic summaries, semantic personal facts, preferences, and retrieval logs.
          </p>
        </div>
        <button
          onClick={loadAll}
          className="flex items-center gap-1.5 text-xs font-medium bg-white border border-slate-200 px-3 py-2 rounded-xl hover:bg-slate-50 cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {/* Semantic Search Bar */}
      <form onSubmit={handleSearch} className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs flex gap-2.5">
        <input
          type="text"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Search memories semantically (e.g., 'exams', 'breakup', 'short questions')..."
          className="flex-1 px-3.5 py-2 rounded-xl border border-slate-200 bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-emerald-600"
        />
        <button
          type="submit"
          className="bg-emerald-700 hover:bg-emerald-800 text-white px-4 py-2 rounded-xl text-xs font-medium flex items-center gap-1.5 cursor-pointer"
        >
          <Search className="w-3.5 h-3.5" />
          Search
        </button>
      </form>

      {searchResults && (
        <div className="bg-emerald-50/70 border border-emerald-300 rounded-2xl p-4 space-y-2 text-xs">
          <div className="flex items-center justify-between font-semibold text-emerald-900">
            <span>Semantic Search Results ({searchResults.memories_retrieved_count})</span>
            <button onClick={() => setSearchResults(null)} className="underline cursor-pointer">
              Clear
            </button>
          </div>
          <p className="text-slate-600">{searchResults.retrieval_reason}</p>
          {searchResults.memories.map((m) => (
            <div key={m.memory_id} className="bg-white p-2.5 rounded-xl border border-emerald-200">
              <div className="flex justify-between text-[11px] text-slate-500">
                <span className="font-semibold text-emerald-800 uppercase">{m.memory_type}</span>
                <span className="font-mono">
                  sim={m.similarity_score} | combined={m.combined_score}
                </span>
              </div>
              <p className="text-slate-800 mt-1">{m.content}</p>
            </div>
          ))}
        </div>
      )}

      {/* Tabs */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-200 pb-2">
        {tabs.map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-medium transition cursor-pointer ${
              tab === t.key
                ? "bg-emerald-700 text-white"
                : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab Content */}
      {loading && memories === null ? (
        <div className="bg-white border border-emerald-900/10 rounded-2xl p-6 shadow-xs space-y-3 animate-pulse">
          <div className="h-5 bg-slate-100 rounded-lg w-1/3" />
          <div className="h-16 bg-slate-100 rounded-xl" />
          <div className="h-16 bg-slate-100 rounded-xl" />
          <div className="h-16 bg-slate-100 rounded-xl" />
        </div>
      ) : (
        <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs text-xs space-y-3">
        {tab === "working" && (
          <div className="space-y-2.5">
            {conversations.map((c) => (
              <div key={c.id} className="p-3 rounded-xl border border-slate-200 space-y-1">
                <div className="flex justify-between font-semibold text-slate-800">
                  <span>{c.title}</span>
                  <span className="font-mono text-emerald-800">{c.active_agent}</span>
                </div>
                <pre className="bg-slate-50 p-2 rounded-lg text-[11px] overflow-x-auto">
                  {JSON.stringify(c.conversation_state, null, 2)}
                </pre>
              </div>
            ))}
            {conversations.length === 0 && <p className="text-slate-400">No active working conversations.</p>}
          </div>
        )}

        {tab === "conversations" && (
          <div className="space-y-2.5">
            {conversations.map((c) => (
              <div key={c.id} className="p-3 rounded-xl border border-slate-200 flex items-center justify-between gap-3">
                <div>
                  <div className="font-semibold text-slate-800">{c.title}</div>
                  <div className="text-slate-500">
                    ID: <span className="font-mono">{c.id.slice(0, 8)}</span> • {c.message_count} messages • Summary:{" "}
                    {c.summary_generated ? "Yes" : "No"}
                  </div>
                </div>
                <button
                  onClick={() => handleRebuildSummary(c.id)}
                  className="px-3 py-1.5 rounded-lg border border-emerald-700/30 text-emerald-800 hover:bg-emerald-50 cursor-pointer"
                >
                  Rebuild Summary
                </button>
              </div>
            ))}
            {conversations.length === 0 && <p className="text-slate-400">No conversations recorded.</p>}
          </div>
        )}

        {tab === "episodic" && (
          <div className="space-y-2.5">
            {(memories?.episodic ?? []).map((e) => (
              <div key={e.id} className="p-3 rounded-xl border border-slate-200 flex justify-between gap-3">
                <div className="space-y-1">
                  <div className="text-slate-800 font-medium">{e.summary}</div>
                  <div className="flex flex-wrap gap-1">
                    {e.topics.map((t, i) => (
                      <span key={i} className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-900 text-[10px]">
                        {t}
                      </span>
                    ))}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Created: {new Date(e.created_at).toLocaleString()} • Conv: {e.conversation_id?.slice(0, 8) ?? "N/A"}
                  </div>
                </div>
                <button onClick={() => handleDelete(e.id)} className="text-rose-600 hover:text-rose-800 cursor-pointer">
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
            {(memories?.episodic ?? []).length === 0 && <p className="text-slate-400">No episodic memories yet.</p>}
          </div>
        )}

        {tab === "semantic" && (
          <div className="space-y-2.5">
            {(memories?.semantic ?? []).map((s) => (
              <div key={s.id} className="p-3 rounded-xl border border-slate-200 flex justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 font-semibold uppercase text-[10px]">
                      {s.memory_category}
                    </span>
                    <span className="text-[11px] text-slate-500">
                      {s.source_type} (conf={s.confidence})
                    </span>
                  </div>
                  <div className="text-slate-800 font-medium">{s.memory_content}</div>
                  <div className="text-[11px] text-slate-500">
                    ID: {s.id.slice(0, 8)} • Created: {new Date(s.created_at).toLocaleString()} • Last Accessed:{" "}
                    {s.last_accessed_at ? new Date(s.last_accessed_at).toLocaleString() : "Never"}
                  </div>
                </div>
                <button onClick={() => handleDelete(s.id)} className="text-rose-600 hover:text-rose-800 cursor-pointer">
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
            {(memories?.semantic ?? []).length === 0 && <p className="text-slate-400">No semantic memories yet.</p>}
          </div>
        )}

        {tab === "preferences" && (
          <div className="space-y-4">
            <form onSubmit={handleSavePref} className="flex flex-wrap gap-2">
              <input
                type="text"
                value={prefKey}
                onChange={(e) => setPrefKey(e.target.value)}
                placeholder="Preference key (e.g. preferred_language)"
                className="border border-slate-200 bg-white text-slate-900 placeholder:text-slate-400 rounded-lg px-3 py-1.5 text-xs focus:outline-none focus:border-emerald-600"
              />
              <input
                type="text"
                value={prefVal}
                onChange={(e) => setPrefVal(e.target.value)}
                placeholder="Value (e.g. English)"
                className="border border-slate-200 bg-white text-slate-900 placeholder:text-slate-400 rounded-lg px-3 py-1.5 text-xs flex-1 focus:outline-none focus:border-emerald-600"
              />
              <button
                type="submit"
                className="bg-emerald-700 text-white px-4 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
              >
                Save Preference
              </button>
            </form>
            <div className="space-y-2">
              {(memories?.preferences ?? []).map((p) => (
                <div key={p.id} className="p-2.5 rounded-xl border border-slate-200 flex justify-between items-center">
                  <div>
                    <span className="font-mono font-semibold text-slate-800">{p.preference_key}:</span>{" "}
                    <span className="text-slate-700">{JSON.stringify(p.preference_value)}</span>
                  </div>
                  <button onClick={() => handleDelete(p.id)} className="text-rose-600 cursor-pointer">
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {tab === "logs" && (
          <div className="space-y-2.5">
            {retrievalLogs.map((r) => (
              <div key={r.id} className="p-3 rounded-xl border border-slate-200 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-slate-800">Query: &ldquo;{r.query_text}&rdquo;</span>
                  <div className="flex items-center gap-2 text-[11px] font-mono">
                    <span
                      className={`px-2 py-0.5 rounded-full ${
                        r.context_included
                          ? "bg-emerald-100 text-emerald-900"
                          : r.retrieval_needed
                          ? "bg-amber-100 text-amber-900"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {r.context_included ? "Memory Used" : r.retrieval_needed ? "Searched (0 Hits)" : "Skipped"}
                    </span>
                    <span className="text-slate-500">{r.retrieval_latency_ms}ms</span>
                    <span className="text-slate-400">{new Date(r.created_at).toLocaleTimeString()}</span>
                  </div>
                </div>
                <div className="text-slate-600">{r.retrieval_reason}</div>
                {r.retrieved_memories_detail && r.retrieved_memories_detail.length > 0 ? (
                  <div className="space-y-1 bg-emerald-50/50 border border-emerald-200/80 rounded-lg p-2">
                    {r.retrieved_memories_detail.map((item) => (
                      <div key={item.id} className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div>
                          <span className="font-semibold text-emerald-900 uppercase mr-1.5">
                            [{item.memory_type}]
                          </span>
                          <span className="text-slate-800">{item.content}</span>
                        </div>
                        <span className="font-mono text-slate-500">
                          score={item.score ?? "N/A"} • id={item.id.slice(0, 8)}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-[11px] text-slate-400 font-mono">
                    needed={String(r.retrieval_needed)} | included={String(r.context_included)} | retrieved=0
                  </div>
                )}
              </div>
            ))}
            {retrievalLogs.length === 0 && <p className="text-slate-400">No retrieval logs yet.</p>}
          </div>
        )}
      </div>
      )}
    </div>
  );
}
