"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  UserCheck,
} from "lucide-react";
import { ChatTherapistRecommendation } from "@/types/mindcare";

interface Props {
  bundle: ChatTherapistRecommendation;
}

export default function TherapistMatchCard({ bundle }: Props) {
  const [showLog, setShowLog] = useState(true);
  const { recommendation: rec, log, disclaimer } = bundle;
  const t = rec.therapist;

  const severityMeta =
    log.severity_level === "crisis"
      ? {
          badge: "Crisis Care Match",
          badgeCls: "bg-rose-100 text-rose-900 border-rose-300",
          wrapCls: "bg-rose-50/50 border-rose-300",
        }
      : log.severity_level === "high_distress"
      ? {
          badge: "High Distress Support",
          badgeCls: "bg-amber-100 text-amber-900 border-amber-300",
          wrapCls: "bg-amber-50/50 border-amber-300",
        }
      : {
          badge: "Professional Care Match",
          badgeCls: "bg-emerald-100 text-emerald-900 border-emerald-300",
          wrapCls: "bg-emerald-50/40 border-emerald-300",
        };

  return (
    <div className={`mt-3 rounded-xl border p-3.5 text-xs space-y-3 ${severityMeta.wrapCls}`}>
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <UserCheck className="w-4 h-4 text-emerald-800" />
            <span className="font-semibold text-slate-900">
              Recommended Specialist (Best Single Match)
            </span>
            <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${severityMeta.badgeCls}`}>
              {severityMeta.badge}
            </span>
          </div>
          <p className="text-[11px] text-slate-600">{log.trigger_reason}</p>
        </div>

        <div className="text-right">
          <div className="text-base font-bold text-emerald-800">
            {(rec.compatibility_score * 100).toFixed(1)}% Match
          </div>
          <div className="text-[10px] text-slate-500">Internal Ranking Signal</div>
        </div>
      </div>

      {/* Single Therapist Details */}
      <div className="bg-white rounded-xl border border-slate-200/90 p-3 space-y-2.5">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h4 className="text-sm font-bold text-slate-900">{t.name}</h4>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-amber-100 text-amber-900">
                {t.verification_status}
              </span>
            </div>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {t.credentials} • {t.experience_years} yrs exp • {t.location}
            </p>
          </div>
          <div className="text-right text-[11px] text-slate-700 font-medium">
            <div>${t.fee}/session</div>
            <div className="text-slate-500">{t.modalities.join(", ")}</div>
          </div>
        </div>

        <p className="text-slate-700 leading-relaxed">{t.profile_description}</p>

        <div className="flex flex-wrap gap-1.5">
          {t.expertise.map((exp) => {
            const isMatched = rec.matching_expertise.includes(exp);
            return (
              <span
                key={exp}
                className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
                  isMatched
                    ? "bg-emerald-700 text-white"
                    : "bg-slate-100 text-slate-700"
                }`}
              >
                {exp}
              </span>
            );
          })}
        </div>

        <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-600 pt-1 border-t border-slate-100">
          <span>
            <strong>Approaches:</strong> {t.approaches.join(", ")}
          </span>
          <span>
            <strong>Languages:</strong> {t.languages.join(", ")}
          </span>
          <span>
            <strong>Availability:</strong> {t.availability}
          </span>
        </div>
      </div>

      {/* Why Recommended Log */}
      <div className="bg-white/90 rounded-xl border border-slate-200/90 p-3 space-y-2">
        <button
          type="button"
          onClick={() => setShowLog((v) => !v)}
          className="w-full flex items-center justify-between text-left font-semibold text-slate-800 cursor-pointer"
        >
          <span className="flex items-center gap-1.5">
            <FileText className="w-3.5 h-3.5 text-emerald-700" />
            Recommendation Log — Why This Therapist Was Recommended
          </span>
          {showLog ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        {showLog && (
          <div className="space-y-2 pt-1 text-[11px] text-slate-700 border-t border-slate-100">
            <div className="flex items-start gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 shrink-0 mt-0.5" />
              <span>
                <strong>Selection Rationale:</strong> {log.selection_rationale}
              </span>
            </div>

            {log.runner_up_comparison && (
              <div className="text-slate-600">
                <strong>Candidate Comparison:</strong> {log.runner_up_comparison}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-1.5">
              <strong className="text-slate-700">Detected Signals:</strong>
              {log.matched_signals.map((sig, i) => (
                <span
                  key={i}
                  className="px-2 py-0.5 rounded-md bg-slate-100 text-slate-800 font-medium"
                >
                  {sig}
                </span>
              ))}
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 bg-slate-50 p-2 rounded-lg font-mono text-[10px]">
              <div>
                <span className="text-slate-500 block">Evaluated / Eligible</span>
                <span className="font-semibold text-slate-900">
                  {log.candidates_evaluated} / {log.eligible_candidates}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Expertise / Approach</span>
                <span className="font-semibold text-slate-900">
                  {rec.feature_breakdown.expertise_score} / {rec.feature_breakdown.approach_score}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Lang / Avail / Budget</span>
                <span className="font-semibold text-slate-900">
                  {rec.feature_breakdown.language_score} / {rec.feature_breakdown.availability_score} / {rec.feature_breakdown.budget_modality_score}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Semantic / Feedback</span>
                <span className="font-semibold text-slate-900">
                  {rec.feature_breakdown.semantic_similarity} / {rec.feature_breakdown.feedback_score}
                </span>
              </div>
            </div>

            {Object.keys(log.filtered_out_reasons).length > 0 && (
              <div className="text-[10px] font-mono text-slate-500">
                Hard filters applied — excluded: {JSON.stringify(log.filtered_out_reasons)}
                {log.constraints_relaxed.length > 0 &&
                  ` | Relaxed to preserve support: ${log.constraints_relaxed.join(", ")}`}
              </div>
            )}

            <div className="text-[10px] font-mono text-slate-400 flex flex-wrap justify-between gap-2">
              <span>Event ID: {log.event_id ?? "logged"}</span>
              <span>Ranking {log.ranking_version}</span>
            </div>
          </div>
        )}
      </div>

      {/* Fictional Demo Notice */}
      <div className="flex items-start gap-1.5 text-[10px] text-amber-900">
        <AlertTriangle className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" />
        <span>{disclaimer}</span>
      </div>
    </div>
  );
}
