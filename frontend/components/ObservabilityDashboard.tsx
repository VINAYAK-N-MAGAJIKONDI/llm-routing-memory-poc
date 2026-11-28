"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from "recharts";
import { Activity, RefreshCw } from "lucide-react";
import { api } from "@/services/api";

interface Props {
  userId: string;
}

const COLORS = ["#15803d", "#0f766e", "#334155", "#d97706", "#dc2626"];

export default function ObservabilityDashboard({ userId }: Props) {
  const [summary, setSummary] = useState<Awaited<ReturnType<typeof api.getObservabilitySummary>> | null>(null);
  const [logs, setLogs] = useState<Awaited<ReturnType<typeof api.getModelLogs>>>([]);
  const [recLogs, setRecLogs] = useState<Awaited<ReturnType<typeof api.getRecommendationLogs>>>([]);
  const [providerFilter, setProviderFilter] = useState("");
  const [agentFilter, setAgentFilter] = useState("");
  const [errorFilter, setErrorFilter] = useState("");
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [s, l, rl] = await Promise.all([
        api.getObservabilitySummary(userId),
        api.getModelLogs(userId, {
          provider: providerFilter || undefined,
          agent: agentFilter || undefined,
          has_error: errorFilter === "" ? undefined : errorFilter === "true",
        }),
        api.getRecommendationLogs(userId),
      ]);
      setSummary(s);
      setLogs(l);
      setRecLogs(rl);
    } finally {
      setLoading(false);
    }
  }, [userId, providerFilter, agentFilter, errorFilter]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      api.getObservabilitySummary(userId),
      api.getModelLogs(userId, {
        provider: providerFilter || undefined,
        agent: agentFilter || undefined,
        has_error: errorFilter === "" ? undefined : errorFilter === "true",
      }),
      api.getRecommendationLogs(userId),
    ])
      .then(([s, l, rl]) => {
        if (!active) return;
        setSummary(s);
        setLogs(l);
        setRecLogs(rl);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [userId, providerFilter, agentFilter, errorFilter]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
            <Activity className="w-5 h-5 text-emerald-700" />
            AI Observability & Telemetry
          </h2>
          <p className="text-xs text-slate-500">
            Real execution logs, provider/model distribution, token counts, latency, and memory retrieval metrics.
          </p>
        </div>
        <button
          onClick={load}
          className="flex items-center gap-1.5 text-xs font-medium bg-white border border-slate-200 px-3 py-2 rounded-xl hover:bg-slate-50 cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {loading && summary === null ? (
        <div className="space-y-5 animate-pulse">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[1, 2, 3, 4].map((i) => (
              <div key={i} className="h-20 bg-slate-100 rounded-2xl" />
            ))}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="h-16 bg-slate-100 rounded-2xl" />
            <div className="h-16 bg-slate-100 rounded-2xl" />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="h-56 bg-slate-100 rounded-2xl" />
            <div className="h-56 bg-slate-100 rounded-2xl" />
          </div>
        </div>
      ) : (
        <>
          {/* KPI Cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: "Total AI Calls", value: summary?.total_calls ?? 0 },
          {
            label: "Tokens (In / Out)",
            value: `${summary?.total_input_tokens ?? 0} / ${summary?.total_output_tokens ?? 0}`,
          },
          { label: "Avg Latency", value: `${summary?.avg_latency_ms ?? 0} ms` },
          {
            label: "Fallback / Error Rate",
            value: `${((summary?.fallback_frequency ?? 0) * 100).toFixed(1)}% / ${((summary?.error_rate ?? 0) * 100).toFixed(1)}%`,
          },
        ].map((kpi) => (
          <div key={kpi.label} className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs">
            <div className="text-xs text-slate-500">{kpi.label}</div>
            <div className="text-xl font-bold text-slate-900 mt-1">{kpi.value}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-2 md:grid-cols-2 gap-4">
        <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs">
          <div className="text-xs text-slate-500">Memory Retrieval Frequency</div>
          <div className="text-lg font-semibold text-emerald-800 mt-1">
            {((summary?.memory_retrieval_frequency ?? 0) * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs">
          <div className="text-xs text-slate-500">Memory Retrieval Hit Rate (When Needed)</div>
          <div className="text-lg font-semibold text-emerald-800 mt-1">
            {((summary?.memory_retrieval_success_rate ?? 0) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Calls by Provider</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary?.provider_distribution ?? []}>
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#15803d" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Calls by Agent</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={summary?.agent_distribution ?? []}
                  dataKey="count"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={80}
                  label
                >
                  {(summary?.agent_distribution ?? []).map((_, idx) => (
                    <Cell key={idx} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Filters & Logs Table */}
      <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-800">Individual Model Execution Logs</h3>
          <div className="flex flex-wrap gap-2 text-xs">
            <select
              value={providerFilter}
              onChange={(e) => setProviderFilter(e.target.value)}
              className="border border-slate-200 bg-white text-slate-800 rounded-lg px-2.5 py-1.5"
            >
              <option value="">All Providers</option>
              <option value="vercel_ai_gateway">Vercel AI Gateway</option>
              <option value="safety_system">Safety System</option>
            </select>
            <select
              value={agentFilter}
              onChange={(e) => setAgentFilter(e.target.value)}
              className="border border-slate-200 bg-white text-slate-800 rounded-lg px-2.5 py-1.5"
            >
              <option value="">All Agents</option>
              <option value="lightweight_conversation">Lightweight</option>
              <option value="deep_listening">Deep Listening</option>
              <option value="guided_reflection">Guided Reflection</option>
              <option value="crisis_safety">Crisis Safety</option>
            </select>
            <select
              value={errorFilter}
              onChange={(e) => setErrorFilter(e.target.value)}
              className="border border-slate-200 bg-white text-slate-800 rounded-lg px-2.5 py-1.5"
            >
              <option value="">All Statuses</option>
              <option value="false">No Error</option>
              <option value="true">Has Error</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-500 border-b border-slate-100">
              <tr>
                <th className="py-2 pr-3">Time</th>
                <th className="py-2 pr-3">Agent</th>
                <th className="py-2 pr-3">Provider / Model</th>
                <th className="py-2 pr-3">Tokens (In/Out/Tot)</th>
                <th className="py-2 pr-3">Latency</th>
                <th className="py-2 pr-3">Fallback</th>
                <th className="py-2">Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {logs.map((l) => (
                <tr key={l.id} className="hover:bg-slate-50/70">
                  <td className="py-2 pr-3 whitespace-nowrap text-slate-500">
                    {new Date(l.created_at).toLocaleTimeString()}
                  </td>
                  <td className="py-2 pr-3 font-medium text-slate-800">{l.agent}</td>
                  <td className="py-2 pr-3 font-mono text-slate-700">
                    {l.provider}: {l.model}
                    {l.simulation_mode && (
                      <span className="ml-1.5 px-1.5 py-0.5 rounded bg-amber-100 text-amber-900 text-[10px]">
                        SIM
                      </span>
                    )}
                  </td>
                  <td className="py-2 pr-3 font-mono">
                    {l.total_tokens !== null
                      ? `${l.input_tokens ?? "?"}/${l.output_tokens ?? "?"}/${l.total_tokens}`
                      : "Unavailable"}
                  </td>
                  <td className="py-2 pr-3 font-mono">{l.total_request_latency_ms}ms</td>
                  <td className="py-2 pr-3">
                    {l.fallback_used ? (
                      <span className="text-rose-700 font-semibold">Yes ({l.fallback_from_provider})</span>
                    ) : (
                      "No"
                    )}
                  </td>
                  <td className="py-2 text-slate-600 max-w-xs truncate" title={l.routing_reason}>
                    {l.routing_reason}
                  </td>
                </tr>
              ))}
              {logs.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-400">
                    No model execution logs yet. Send a message in Chat or Playground.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Critical Situation Therapist Recommendation Audit Logs */}
      <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs space-y-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-800">
            Critical-Situation Therapist Recommendation Logs
          </h3>
          <p className="text-xs text-slate-500">
            Audit trail showing when a single specialist therapist was automatically recommended during chat and why.
          </p>
        </div>

        <div className="space-y-2.5">
          {recLogs.map((rl) => {
            const topScore = rl.ranking_scores?.[0];
            const rationale = rl.recommendation_payload?.log?.selection_rationale;
            return (
              <div key={rl.id} className="p-3 rounded-xl border border-slate-200 text-xs space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900">
                    {topScore?.therapist_name || rl.recommended_therapist_ids?.[0] || "Specialist Match"}
                    {topScore?.score !== undefined && (
                      <span className="ml-2 font-mono text-emerald-800">
                        ({(topScore.score * 100).toFixed(1)}% compatibility)
                      </span>
                    )}
                  </span>
                  <span className="text-[11px] text-slate-400">
                    {new Date(rl.created_at).toLocaleString()}
                  </span>
                </div>
                <div className="text-slate-700">
                  <strong>Trigger Reason:</strong>{" "}
                  {rl.trigger_reason || "Manual or profile match query"}
                </div>
                {rationale && (
                  <div className="text-slate-600">
                    <strong>Why Selected:</strong> {rationale}
                  </div>
                )}
              </div>
            );
          })}
          {recLogs.length === 0 && (
            <p className="text-xs text-slate-400 py-4 text-center">
              No critical-situation therapist recommendations triggered yet.
            </p>
          )}
        </div>
      </div>
      </>
      )}
    </div>
  );
}
