"use client";

import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Search, UserCheck } from "lucide-react";
import { api } from "@/services/api";
import { TherapistMatchResponse } from "@/types/mindcare";

interface Props {
  userId: string;
}

export default function TherapistDiscovery({ userId }: Props) {
  const [concerns, setConcerns] = useState(
    "Exam anxiety, academic stress, and difficulty maintaining a daily routine"
  );
  const [language, setLanguage] = useState("English");
  const [maxBudget, setMaxBudget] = useState("100");
  const [modality, setModality] = useState<"" | "online" | "in-person" | "hybrid">("online");
  const [approach, setApproach] = useState("CBT");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<TherapistMatchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showCompare, setShowCompare] = useState(false);

  const handleMatch = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await api.matchTherapists(userId, {
        concerns,
        preferred_language: language || undefined,
        max_budget: maxBudget ? Number(maxBudget) : undefined,
        preferred_modality: modality || undefined,
        preferred_approach: approach || undefined,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to match therapists");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="bg-amber-50 border border-amber-300 rounded-2xl p-3.5 text-xs text-amber-950 flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <strong>Fictional Demonstration Data:</strong> All 32 therapist profiles are fictional demo records (not licensed or verified clinicians). Compatibility scores are internal ranking signals, not clinical predictions of treatment success.
        </div>
      </div>

      {/* Search Preferences Form */}
      <form
        onSubmit={handleMatch}
        className="bg-white border border-emerald-900/10 rounded-2xl p-5 shadow-xs space-y-4"
      >
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <UserCheck className="w-5 h-5 text-emerald-700" />
            Explainable Psychologist Recommendation Engine
          </h2>
          {result && result.recommendations.length > 0 && (
            <button
              type="button"
              onClick={() => setShowCompare((v) => !v)}
              className="text-xs font-medium px-3 py-1.5 rounded-xl border border-emerald-700/30 text-emerald-800 hover:bg-emerald-50 cursor-pointer"
            >
              {showCompare ? "Hide Comparison Table" : "Compare Top 5 Candidates"}
            </button>
          )}
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1">
            Stated Concerns & Goals (never uses inferred diagnosis)
          </label>
          <textarea
            rows={2}
            value={concerns}
            onChange={(e) => setConcerns(e.target.value)}
            placeholder="Describe your concerns and goals..."
            className="w-full px-3.5 py-2 rounded-xl border border-slate-200 bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-emerald-600"
          />
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
          <div>
            <label className="block text-slate-600 mb-1">Preferred Language</label>
            <input
              type="text"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              placeholder="e.g. English"
              className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white text-slate-900 placeholder:text-slate-400"
            />
          </div>
          <div>
            <label className="block text-slate-600 mb-1">Max Budget ($/session)</label>
            <input
              type="number"
              value={maxBudget}
              onChange={(e) => setMaxBudget(e.target.value)}
              placeholder="e.g. 100"
              className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white text-slate-900 placeholder:text-slate-400"
            />
          </div>
          <div>
            <label className="block text-slate-600 mb-1">Session Format</label>
            <select
              value={modality}
              onChange={(e) => setModality(e.target.value as "" | "online" | "in-person" | "hybrid")}
              className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white text-slate-900"
            >
              <option value="">Any</option>
              <option value="online">Online</option>
              <option value="in-person">In-Person</option>
              <option value="hybrid">Hybrid</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-600 mb-1">Preferred Approach</label>
            <input
              type="text"
              value={approach}
              onChange={(e) => setApproach(e.target.value)}
              placeholder="e.g. CBT, ACT"
              className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white text-slate-900 placeholder:text-slate-400"
            />
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="bg-emerald-700 hover:bg-emerald-800 text-white px-5 py-2.5 rounded-xl text-xs font-medium flex items-center gap-2 cursor-pointer"
        >
          <Search className="w-4 h-4" />
          {loading ? "Evaluating & Ranking..." : "Find Top 5 Matches"}
        </button>

        {error && <p className="text-xs text-rose-700">{error}</p>}
      </form>

      {result && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between text-xs text-slate-600 bg-white px-4 py-2.5 rounded-xl border border-slate-200">
            <span>
              Evaluated <strong>{result.total_candidates_evaluated}</strong> profiles →{" "}
              <strong>{result.eligible_candidates_count}</strong> passed hard eligibility filters
            </span>
            <span className="font-mono">
              Filtered out: {JSON.stringify(result.filtered_out_reasons)}
            </span>
          </div>

          {showCompare && result.recommendations.length > 0 && (
            <div className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs overflow-x-auto">
              <h3 className="text-sm font-semibold text-slate-800 mb-3">Top 5 Candidate Comparison</h3>
              <table className="w-full text-xs text-left">
                <thead className="border-b border-slate-200 text-slate-500">
                  <tr>
                    <th className="py-2 pr-3">Rank</th>
                    <th className="py-2 pr-3">Name</th>
                    <th className="py-2 pr-3">Score</th>
                    <th className="py-2 pr-3">Fee</th>
                    <th className="py-2 pr-3">Experience</th>
                    <th className="py-2 pr-3">Languages</th>
                    <th className="py-2">Approaches</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.recommendations.map((r) => (
                    <tr key={r.therapist.id}>
                      <td className="py-2 pr-3 font-bold">#{r.rank}</td>
                      <td className="py-2 pr-3 font-medium">{r.therapist.name}</td>
                      <td className="py-2 pr-3 font-mono text-emerald-800 font-semibold">
                        {(r.compatibility_score * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 pr-3">${r.therapist.fee}</td>
                      <td className="py-2 pr-3">{r.therapist.experience_years} yrs</td>
                      <td className="py-2 pr-3">{r.therapist.languages.join(", ")}</td>
                      <td className="py-2">{r.therapist.approaches.join(", ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* Recommendation Cards */}
          <div className="space-y-3">
            {result.recommendations.map((rec) => (
              <div
                key={rec.therapist.id}
                className="bg-white border border-emerald-900/10 rounded-2xl p-4 shadow-xs space-y-3"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded-full bg-emerald-700 text-white text-xs font-bold">
                        #{rec.rank}
                      </span>
                      <h3 className="text-sm font-bold text-slate-900">{rec.therapist.name}</h3>
                      <span className="text-[11px] px-2 py-0.5 rounded-full bg-amber-100 text-amber-900">
                        {rec.therapist.verification_status}
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 mt-0.5">
                      {rec.therapist.credentials} • {rec.therapist.experience_years} yrs exp • {rec.therapist.location}
                    </p>
                  </div>
                  <div className="text-right">
                    <div className="text-lg font-bold text-emerald-800">
                      {(rec.compatibility_score * 100).toFixed(1)}%
                    </div>
                    <div className="text-[10px] text-slate-400">Internal Ranking Signal</div>
                  </div>
                </div>

                <p className="text-xs text-slate-700">{rec.therapist.profile_description}</p>

                <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 text-[11px] bg-slate-50 p-2.5 rounded-xl">
                  <div>
                    <span className="text-slate-400 block">Expertise (30%)</span>
                    <span className="font-mono font-semibold">{rec.feature_breakdown.expertise_score}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block">Approach (20%)</span>
                    <span className="font-mono font-semibold">{rec.feature_breakdown.approach_score}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block">Language (15%)</span>
                    <span className="font-mono font-semibold">{rec.feature_breakdown.language_score}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block">Availability (15%)</span>
                    <span className="font-mono font-semibold">{rec.feature_breakdown.availability_score}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block">Budget/Mod (10%)</span>
                    <span className="font-mono font-semibold">{rec.feature_breakdown.budget_modality_score}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block">Feedback (10%)</span>
                    <span className="font-mono font-semibold">{rec.feature_breakdown.feedback_score}</span>
                  </div>
                </div>

                <div className="text-xs text-slate-700 flex items-start gap-1.5">
                  <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0 mt-0.5" />
                  <span>{rec.explanation}</span>
                </div>

                <div className="flex flex-wrap gap-3 text-[11px] text-slate-500">
                  <span><strong>Language:</strong> {rec.language_match}</span>
                  <span><strong>Budget:</strong> {rec.budget_match}</span>
                  <span><strong>Availability:</strong> {rec.availability_match}</span>
                </div>
              </div>
            ))}
            {result.recommendations.length === 0 && (
              <p className="text-sm text-slate-500 text-center py-6 bg-white rounded-2xl border border-slate-200">
                No candidates matched all hard filters. Try relaxing budget or modality constraints.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
