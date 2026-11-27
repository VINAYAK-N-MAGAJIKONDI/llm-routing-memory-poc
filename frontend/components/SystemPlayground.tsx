"use client";

import React, { useState } from "react";
import { FlaskConical, Play } from "lucide-react";
import TherapistMatchCard from "@/components/TherapistMatchCard";
import { api } from "@/services/api";
import { ChatResponse } from "@/types/mindcare";

interface Props {
  userId: string;
}

export default function SystemPlayground({ userId }: Props) {
  const [message, setMessage] = useState(
    "Can we do a guided reflection exercise to challenge my unhelpful thoughts about failing my exams?"
  );
  const [conversationId, setConversationId] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [res, setRes] = useState<ChatResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const presets = [
    { label: "Greeting (Lightweight)", text: "Good morning" },
    {
      label: "Long Narrative (Deep Listening)",
      text: "Today was really hard. I have been struggling with exams, sleeping poorly, and worrying about disappointing my family all week.",
    },
    {
      label: "Guided Reflection (CBT)",
      text: "Can we do a CBT guided reflection exercise?",
    },
    { label: "Short Continuation ('yes')", text: "yes" },
    {
      label: "Memory Recall",
      text: "Do you remember what I told you about my exams?",
    },
    {
      label: "Critical Distress (Therapist Match)",
      text: "I am having severe panic attacks, I can't breathe and I feel completely hopeless.",
    },
  ];

  const runTest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!message.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const out = await api.sendChat(userId, {
        message: message.trim(),
        conversation_id: conversationId.trim() || null,
        consent_to_memory: true,
      });
      setRes(out);
      setConversationId(out.conversation_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Test execution failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="bg-white border border-emerald-900/10 rounded-2xl p-5 shadow-xs space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-emerald-700" />
            Developer System Playground
          </h2>
          <p className="text-xs text-slate-500">
            Inspect live routing decisions, memory retrieval traces, token consumption, and model outputs.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {presets.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => setMessage(p.text)}
              className="text-xs px-3 py-1.5 rounded-xl bg-emerald-50 text-emerald-900 border border-emerald-200 hover:bg-emerald-100 cursor-pointer"
            >
              {p.label}
            </button>
          ))}
        </div>

        <form onSubmit={runTest} className="space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="md:col-span-2">
              <label className="block text-xs font-medium text-slate-600 mb-1">Test Message</label>
              <input
                type="text"
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                placeholder="Enter a test message to inspect routing, memory, and safety matching..."
                className="w-full px-3.5 py-2 rounded-xl border border-slate-200 bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-emerald-600"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Conversation ID (optional, for state continuation)
              </label>
              <input
                type="text"
                value={conversationId}
                onChange={(e) => setConversationId(e.target.value)}
                placeholder="Auto-filled after first run"
                className="w-full px-3.5 py-2 rounded-xl border border-slate-200 bg-white text-xs font-mono text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-emerald-600"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="bg-emerald-700 hover:bg-emerald-800 text-white px-5 py-2 rounded-xl text-xs font-medium flex items-center gap-2 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {loading ? "Running Pipeline..." : "Run Routing & Memory Pipeline"}
          </button>
        </form>

        {error && <p className="text-xs text-rose-700">{error}</p>}
      </div>

      {res && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
          <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs space-y-2">
            <h3 className="font-semibold text-slate-800">1. Routing Decision & Token Usage</h3>
            <pre className="bg-slate-900 text-emerald-200 p-3 rounded-xl overflow-x-auto text-[11px]">
              {JSON.stringify(
                {
                  routing_decision: res.execution.routing_decision,
                  token_usage: res.execution.token_usage,
                  latencies_ms: {
                    model: res.execution.model_latency_ms,
                    memory: res.execution.memory_retrieval_latency_ms,
                    total: res.execution.total_request_latency_ms,
                  },
                  simulation_mode: res.execution.simulation_mode,
                  conversation_state: res.conversation_state,
                },
                null,
                2
              )}
            </pre>
          </div>

          <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs space-y-2">
            <h3 className="font-semibold text-slate-800">2. Memory Retrieval Trace</h3>
            <pre className="bg-slate-900 text-sky-200 p-3 rounded-xl overflow-x-auto text-[11px]">
              {JSON.stringify(res.memory_retrieval, null, 2)}
            </pre>
          </div>

          <div className="lg:col-span-2 bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs space-y-2">
            <h3 className="font-semibold text-slate-800">3. Final Assistant Response</h3>
            <p className="text-sm text-slate-800 whitespace-pre-wrap bg-emerald-50/50 p-3.5 rounded-xl border border-emerald-200">
              {res.response}
            </p>
            {res.therapist_recommendation && (
              <TherapistMatchCard bundle={res.therapist_recommendation} />
            )}
          </div>
        </div>
      )}
    </div>
  );
}
