"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Database,
  FlaskConical,
  MessageCircle,
} from "lucide-react";
import ChatWorkspace from "@/components/ChatWorkspace";
import MemoryExplorer from "@/components/MemoryExplorer";
import ObservabilityDashboard from "@/components/ObservabilityDashboard";
import SystemPlayground from "@/components/SystemPlayground";
import { api } from "@/services/api";

type NavSection = "chat" | "observability" | "memory" | "playground";

export default function HomePage() {
  const [section, setSection] = useState<NavSection>("chat");
  const [userId, setUserId] = useState("00000000-0000-0000-0000-000000000001");
  const [healthStatus, setHealthStatus] = useState<string>("checking...");

  useEffect(() => {
    api
      .health()
      .then((h) => setHealthStatus(`${h.status} (${h.database})`))
      .catch(() => setHealthStatus("backend unreachable"));
  }, []);

  const navItems: Array<{ key: NavSection; label: string; icon: React.ReactNode }> = [
    { key: "chat", label: "Home / Chat", icon: <MessageCircle className="w-4 h-4" /> },
    { key: "observability", label: "AI Observability", icon: <Activity className="w-4 h-4" /> },
    { key: "memory", label: "Memory Explorer", icon: <Database className="w-4 h-4" /> },
    { key: "playground", label: "System Playground", icon: <FlaskConical className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navigation */}
      <header className="bg-white border-b border-emerald-900/10 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-emerald-700 text-white flex items-center justify-center shadow-xs">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-sm font-bold text-slate-900 leading-tight">
                LLM Routing &amp; Memory POC
              </h1>
              <p className="text-[11px] text-slate-500">
                3-Model Routing • Multi-Layer Memory • Critical Support Matching
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1">
            {navItems.map((item) => (
              <button
                key={item.key}
                onClick={() => setSection(item.key)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium transition cursor-pointer ${
                  section === item.key
                    ? "bg-emerald-700 text-white"
                    : "text-slate-600 hover:bg-emerald-50 hover:text-emerald-900"
                }`}
              >
                {item.icon}
                {item.label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2 text-[11px]">
            <select
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              title="Active Demo User (Data Isolation)"
              className="border border-slate-200 rounded-lg px-2 py-1 text-slate-700 bg-slate-50"
            >
              <option value="00000000-0000-0000-0000-000000000001">Demo User A</option>
              <option value="00000000-0000-0000-0000-000000000002">Demo User B (Isolated)</option>
            </select>
            <span
              className={`px-2 py-1 rounded-full font-mono ${
                healthStatus.startsWith("ok")
                  ? "bg-emerald-100 text-emerald-900"
                  : "bg-amber-100 text-amber-900"
              }`}
            >
              API: {healthStatus}
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-5">
        <div className={section === "chat" ? "block" : "hidden"}>
          <ChatWorkspace userId={userId} />
        </div>
        <div className={section === "observability" ? "block" : "hidden"}>
          <ObservabilityDashboard userId={userId} />
        </div>
        <div className={section === "memory" ? "block" : "hidden"}>
          <MemoryExplorer userId={userId} />
        </div>
        <div className={section === "playground" ? "block" : "hidden"}>
          <SystemPlayground userId={userId} />
        </div>
      </main>
    </div>
  );
}
