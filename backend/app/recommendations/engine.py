import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.orm_models import RecommendationEventORM, TherapistORM, UserPreferenceORM
from app.memory.embeddings import EmbeddingService, get_embedding_service
from app.recommendations.seed_data import FICTIONAL_THERAPISTS
from app.schemas.models import (
    ChatTherapistRecommendation,
    FeatureBreakdown,
    TherapistMatchRequest,
    TherapistMatchResponse,
    TherapistProfile,
    TherapistRecommendation,
    TherapistRecommendationLog,
)

VALID_CREDENTIAL_TOKENS = ["ph.d", "psy.d", "lmft", "lcsw", "lpc", "lmhc", "m.a.", "m.s.", "msw", "m.ed"]

RECOMMENDATION_DISCLAIMER = (
    "All therapist profiles shown are FICTIONAL DEMONSTRATION DATA and are NOT licensed or verified providers. "
    "Compatibility scores are internal ranking signals, not clinical predictions or probabilities of treatment success."
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) > 2}


def _has_valid_credentials(credentials: str) -> bool:
    lower = credentials.lower()
    return any(tok in lower for tok in VALID_CREDENTIAL_TOKENS)


def _to_profile(t: TherapistORM) -> TherapistProfile:
    return TherapistProfile(
        id=t.id,
        name=t.name,
        credentials=t.credentials,
        verification_status=t.verification_status,
        experience_years=t.experience_years,
        languages=t.languages or [],
        expertise=t.expertise or [],
        approaches=t.approaches or [],
        modalities=t.modalities or [],
        fee=t.fee,
        availability=t.availability,
        location=t.location,
        profile_description=t.profile_description,
        professional_experience=t.professional_experience,
        client_feedback_score=t.client_feedback_score,
        client_feedback_count=t.client_feedback_count or 0,
        is_fictional_demo=True if t.is_fictional_demo is None else bool(t.is_fictional_demo),
    )


_therapists_seeded_cache: bool = False


async def ensure_therapists_seeded(db: AsyncSession, embedder: Optional[EmbeddingService] = None) -> int:
    global _therapists_seeded_cache
    if _therapists_seeded_cache:
        return 0
    res = await db.execute(select(TherapistORM).limit(1))
    if res.scalar_one_or_none() is not None:
        _therapists_seeded_cache = True
        return 0
    emb = embedder or get_embedding_service()
    for item in FICTIONAL_THERAPISTS:
        text_for_vec = (
            f"{' '.join(item['expertise'])} {' '.join(item['approaches'])} "
            f"{item['profile_description']} {item['professional_experience']}"
        )
        db.add(
            TherapistORM(
                name=item["name"],
                credentials=item["credentials"],
                verification_status=item["verification_status"],
                experience_years=item["experience_years"],
                languages=item["languages"],
                expertise=item["expertise"],
                approaches=item["approaches"],
                modalities=item["modalities"],
                fee=item["fee"],
                availability=item["availability"],
                location=item["location"],
                profile_description=item["profile_description"],
                professional_experience=item["professional_experience"],
                client_feedback_score=item["client_feedback_score"],
                client_feedback_count=item["client_feedback_count"],
                is_fictional_demo=True,
                embedding=emb.embed(text_for_vec),
            )
        )
    await db.commit()
    return len(FICTIONAL_THERAPISTS)


class TherapistRecommendationEngine:
    RANKING_VERSION = "v1.0"

    def __init__(self, settings: Settings | None = None, embedder: EmbeddingService | None = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_service()

    def filter_candidates(
        self,
        therapists: List[TherapistORM],
        req: TherapistMatchRequest,
    ) -> Tuple[List[TherapistORM], Dict[str, int]]:
        eligible: List[TherapistORM] = []
        filtered_reasons: Dict[str, int] = {}

        def _reject(reason: str):
            filtered_reasons[reason] = filtered_reasons.get(reason, 0) + 1

        for t in therapists:
            if not _has_valid_credentials(t.credentials or ""):
                _reject("invalid_credentials")
                continue
            if req.require_verified and t.verification_status != "verified":
                _reject("unverified_demo_profile")
                continue
            if req.preferred_language:
                langs = [l.lower() for l in (t.languages or [])]
                if req.preferred_language.strip().lower() not in langs:
                    _reject("language_mismatch")
                    continue
            if req.max_budget is not None and t.fee > req.max_budget:
                _reject("over_budget")
                continue
            if req.preferred_modality:
                mods = [m.lower() for m in (t.modalities or [])]
                if req.preferred_modality.lower() not in mods:
                    _reject("modality_mismatch")
                    continue
            if req.location and req.preferred_modality == "in-person":
                if req.location.strip().lower() not in (t.location or "").lower():
                    _reject("location_mismatch")
                    continue
            if req.preferred_availability:
                avail_req = req.preferred_availability.strip().lower()
                avail_t = (t.availability or "").lower()
                if avail_req and avail_req not in avail_t and "flexible" not in avail_t:
                    _reject("availability_mismatch")
                    continue
            eligible.append(t)

        return eligible, filtered_reasons

    def score_candidate(
        self,
        t: TherapistORM,
        req: TherapistMatchRequest,
        query_vec: List[float],
    ) -> TherapistRecommendation:
        concern_toks = _tokens(req.concerns)
        exp_list = t.expertise or []
        exp_toks = _tokens(" ".join(exp_list) + " " + (t.profile_description or ""))

        # Semantic similarity between user concerns and therapist profile
        t_vec = t.embedding or self.embedder.embed(
            f"{' '.join(exp_list)} {' '.join(t.approaches or [])} {t.profile_description}"
        )
        sem_sim = self.embedder.cosine_similarity(query_vec, t_vec)

        matching_expertise = [
            e for e in exp_list if _tokens(e) & concern_toks or e.lower() in req.concerns.lower()
        ]
        kw_exp = min(1.0, len(matching_expertise) / max(1, min(3, len(exp_list)))) if exp_list else 0.0
        expertise_score = round(min(1.0, 0.65 * sem_sim + 0.35 * kw_exp), 4)

        # Approach compatibility
        approaches = t.approaches or []
        matching_approaches: List[str] = []
        if req.preferred_approach:
            pref_app = req.preferred_approach.strip().lower()
            matching_approaches = [a for a in approaches if pref_app in a.lower() or a.lower() in pref_app]
            approach_score = 1.0 if matching_approaches else 0.25
        else:
            approach_score = 0.75 if approaches else 0.0

        # Language compatibility
        langs = t.languages or []
        if req.preferred_language:
            lang_match = req.preferred_language if req.preferred_language.lower() in [l.lower() for l in langs] else "Missing"
            language_score = 1.0 if lang_match != "Missing" else 0.0
        else:
            lang_match = f"Supports {', '.join(langs)}" if langs else "Not specified"
            language_score = 1.0 if langs else 0.4

        # Availability compatibility
        if req.preferred_availability:
            avail_match = t.availability
            availability_score = 1.0 if req.preferred_availability.lower() in t.availability.lower() else 0.7
        else:
            avail_match = t.availability or "Not specified"
            availability_score = 0.85 if t.availability else 0.3

        # Budget & Modality compatibility
        if req.max_budget is not None and req.max_budget > 0:
            budget_ratio = max(0.0, min(1.0, (req.max_budget - t.fee) / req.max_budget + 0.5))
            budget_match = f"${t.fee:.0f}/session (within ${req.max_budget:.0f} budget)"
        else:
            budget_ratio = max(0.3, min(1.0, 1.0 - (t.fee / 200.0)))
            budget_match = f"${t.fee:.0f}/session"

        modality_ok = 1.0 if (not req.preferred_modality or req.preferred_modality in [m.lower() for m in (t.modalities or [])]) else 0.0
        budget_modality_score = round(0.6 * budget_ratio + 0.4 * modality_ok, 4)

        # Reliable feedback signal (Bayesian-smoothed rating)
        if t.client_feedback_score is not None and t.client_feedback_count > 0:
            prior = 4.2
            m_weight = 10.0
            smoothed = (t.client_feedback_score * t.client_feedback_count + prior * m_weight) / (
                t.client_feedback_count + m_weight
            )
            feedback_score = round(max(0.0, min(1.0, (smoothed - 3.0) / 2.0)), 4)
        else:
            feedback_score = 0.5  # Neutral when feedback is missing

        # Weighted final score (deterministic)
        total_score = (
            self.settings.rec_weight_expertise * expertise_score
            + self.settings.rec_weight_approach * approach_score
            + self.settings.rec_weight_language * language_score
            + self.settings.rec_weight_availability * availability_score
            + self.settings.rec_weight_budget_modality * budget_modality_score
            + self.settings.rec_weight_feedback * feedback_score
        )
        total_score = round(max(0.0, min(1.0, total_score)), 4)

        mismatches: List[str] = ["Fictional demo profile (unverified, non-clinical demonstration data)."]
        if t.client_feedback_score is None:
            mismatches.append("Client feedback metrics unavailable.")
        if req.preferred_approach and not matching_approaches:
            mismatches.append(f"Preferred approach '{req.preferred_approach}' not explicitly listed.")
        if not matching_expertise:
            mismatches.append("Matched via semantic profile similarity rather than exact expertise tag.")

        explanation = (
            f"Ranked with compatibility score {total_score:.2f} based on "
            f"{'matching expertise (' + ', '.join(matching_expertise) + ')' if matching_expertise else 'semantic profile alignment'}, "
            f"approaches ({', '.join(approaches)}), fee ${t.fee:.0f}, and {t.experience_years} yrs experience."
        )

        return TherapistRecommendation(
            rank=0,
            therapist=_to_profile(t),
            compatibility_score=total_score,
            feature_breakdown=FeatureBreakdown(
                expertise_score=expertise_score,
                approach_score=round(approach_score, 4),
                language_score=round(language_score, 4),
                availability_score=round(availability_score, 4),
                budget_modality_score=budget_modality_score,
                feedback_score=feedback_score,
                semantic_similarity=round(sem_sim, 4),
            ),
            matching_expertise=matching_expertise,
            matching_approaches=matching_approaches or approaches[:2],
            language_match=lang_match,
            budget_match=budget_match,
            availability_match=avail_match,
            explanation=explanation,
            mismatches_or_gaps=mismatches,
        )

    async def recommend(
        self,
        db: AsyncSession,
        req: TherapistMatchRequest,
        user_id: str,
        top_n: int = 5,
    ) -> TherapistMatchResponse:
        await ensure_therapists_seeded(db, self.embedder)
        res = await db.execute(select(TherapistORM))
        all_therapists = res.scalars().all()

        eligible, filtered_reasons = self.filter_candidates(all_therapists, req)
        query_vec = self.embedder.embed(req.concerns)

        scored = [self.score_candidate(t, req, query_vec) for t in eligible]
        # Deterministic stable sort: compatibility_score desc, experience desc, name asc
        scored.sort(
            key=lambda r: (-r.compatibility_score, -r.therapist.experience_years, r.therapist.name)
        )
        top_recs = scored[:top_n]
        for idx, rec in enumerate(top_recs, start=1):
            rec.rank = idx

        db.add(
            RecommendationEventORM(
                user_id=user_id,
                preferences_snapshot=req.model_dump(exclude={"user_id"}),
                recommended_therapist_ids=[r.therapist.id for r in top_recs],
                ranking_scores=[
                    {"therapist_id": r.therapist.id, "score": r.compatibility_score}
                    for r in top_recs
                ],
                ranking_version=self.RANKING_VERSION,
            )
        )
        await db.commit()

        return TherapistMatchResponse(
            disclaimer=RECOMMENDATION_DISCLAIMER,
            total_candidates_evaluated=len(all_therapists),
            eligible_candidates_count=len(eligible),
            filtered_out_reasons=filtered_reasons,
            ranking_version=self.RANKING_VERSION,
            recommendations=top_recs,
        )

    async def _load_user_match_preferences(
        self, db: AsyncSession, user_id: str
    ) -> Dict[str, Any]:
        res = await db.execute(
            select(UserPreferenceORM).where(UserPreferenceORM.user_id == user_id)
        )
        prefs: Dict[str, Any] = {}
        for row in res.scalars().all():
            prefs[row.preference_key] = row.preference_value
        return prefs

    async def recommend_one_for_chat(
        self,
        db: AsyncSession,
        user_id: str,
        conversation_id: str,
        message_id: Optional[str],
        user_message: str,
        severity_level: Literal["crisis", "high_distress", "explicit_request"],
        trigger_reason: str,
        matched_signals: List[str],
        focus_terms: str = "",
        memory_snippets: Optional[List[str]] = None,
    ) -> Optional[ChatTherapistRecommendation]:
        """
        Recommend ONLY the single best-matched therapist during a critical chat
        situation along with an explicit, explainable decision log.
        """
        await ensure_therapists_seeded(db, self.embedder)
        res = await db.execute(select(TherapistORM))
        all_therapists = res.scalars().all()
        if not all_therapists:
            return None

        prefs = await self._load_user_match_preferences(db, user_id)
        pref_lang = str(prefs.get("preferred_language", "")).strip() or None
        raw_budget = prefs.get("therapist_budget") or prefs.get("max_budget")
        pref_budget: Optional[float] = None
        if raw_budget is not None:
            try:
                pref_budget = float(str(raw_budget).replace("$", "").strip())
            except Exception:
                pref_budget = None
        raw_mod = str(prefs.get("preferred_modality") or prefs.get("session_modality") or "").strip().lower()
        pref_mod = raw_mod if raw_mod in ("online", "in-person", "hybrid") else None
        pref_loc = str(prefs.get("location", "")).strip() or None
        pref_app = str(prefs.get("preferred_approach", "")).strip() or None
        if not pref_app and severity_level == "crisis":
            pref_app = "DBT"
        pref_avail = str(prefs.get("preferred_availability", "")).strip() or None

        # Synthesize non-diagnostic matching concerns from message, signals, and context
        parts = [user_message.strip()]
        if focus_terms.strip():
            parts.append(focus_terms.strip())
        if memory_snippets:
            parts.extend(memory_snippets[:3])
        concerns_synthesized = " | ".join(p for p in parts if p)[:1800]

        applied_prefs: Dict[str, Any] = {}
        if pref_lang:
            applied_prefs["preferred_language"] = pref_lang
        if pref_budget is not None:
            applied_prefs["max_budget"] = pref_budget
        if pref_mod:
            applied_prefs["preferred_modality"] = pref_mod
        if pref_loc:
            applied_prefs["location"] = pref_loc
        if pref_app:
            applied_prefs["preferred_approach"] = pref_app
        if pref_avail:
            applied_prefs["preferred_availability"] = pref_avail

        req = TherapistMatchRequest(
            concerns=concerns_synthesized,
            preferred_language=pref_lang,
            max_budget=pref_budget,
            preferred_modality=pref_mod,  # type: ignore
            location=pref_loc,
            preferred_approach=pref_app,
            preferred_availability=pref_avail,
        )

        eligible, filtered_reasons = self.filter_candidates(all_therapists, req)
        constraints_relaxed: List[str] = []

        # In critical situations, gracefully relax optional filters step-by-step if 0 match
        if not eligible:
            relax_order = [
                ("preferred_availability", "availability"),
                ("location", "location"),
                ("max_budget", "budget"),
                ("preferred_modality", "session modality"),
                ("preferred_language", "language"),
            ]
            relaxed_req = req.model_copy()
            for field_name, label in relax_order:
                if getattr(relaxed_req, field_name) is not None:
                    setattr(relaxed_req, field_name, None)
                    constraints_relaxed.append(label)
                    eligible, filtered_reasons = self.filter_candidates(all_therapists, relaxed_req)
                    if eligible:
                        req = relaxed_req
                        break

        if not eligible:
            return None

        query_vec = self.embedder.embed(concerns_synthesized)
        scored = [self.score_candidate(t, req, query_vec) for t in eligible]
        scored.sort(
            key=lambda r: (-r.compatibility_score, -r.therapist.experience_years, r.therapist.name)
        )

        top_one = scored[0]
        top_one.rank = 1

        runner_up_comp: Optional[str] = None
        if len(scored) > 1:
            second = scored[1]
            margin_pct = round((top_one.compatibility_score - second.compatibility_score) * 100, 1)
            runner_up_comp = (
                f"Ranked #1 out of {len(eligible)} eligible clinicians (+{margin_pct}% ahead of "
                f"runner-up {second.therapist.name} at {(second.compatibility_score * 100):.1f}%)."
            )
        else:
            runner_up_comp = f"Only eligible specialist matching all criteria ({len(eligible)}/{len(all_therapists)})."

        matched_exp_str = (
            ", ".join(top_one.matching_expertise)
            if top_one.matching_expertise
            else ", ".join(top_one.therapist.expertise[:3])
        )
        selection_rationale = (
            f"Selected {top_one.therapist.name} ({(top_one.compatibility_score * 100):.1f}% compatibility) "
            f"based on semantic similarity ({top_one.feature_breakdown.semantic_similarity:.2f}), "
            f"expertise in {matched_exp_str}, therapeutic approaches ({', '.join(top_one.therapist.approaches)}), "
            f"and {top_one.therapist.experience_years} yrs experience."
        )
        if constraints_relaxed:
            selection_rationale += f" (Relaxed constraints to ensure support: {', '.join(constraints_relaxed)}.)"

        event = RecommendationEventORM(
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            trigger_reason=trigger_reason,
            preferences_snapshot={
                "severity_level": severity_level,
                "matched_signals": matched_signals,
                "applied_preferences": applied_prefs,
                "constraints_relaxed": constraints_relaxed,
                "concerns": concerns_synthesized[:500],
            },
            recommended_therapist_ids=[top_one.therapist.id],
            ranking_scores=[
                {
                    "therapist_id": top_one.therapist.id,
                    "therapist_name": top_one.therapist.name,
                    "score": top_one.compatibility_score,
                }
            ],
            ranking_version=self.RANKING_VERSION,
        )
        db.add(event)
        await db.flush()

        log = TherapistRecommendationLog(
            triggered=True,
            trigger_reason=trigger_reason,
            severity_level=severity_level,
            matched_signals=matched_signals,
            concerns_synthesized=concerns_synthesized[:300],
            applied_preferences=applied_prefs,
            constraints_relaxed=constraints_relaxed,
            candidates_evaluated=len(all_therapists),
            eligible_candidates=len(eligible),
            filtered_out_reasons=filtered_reasons,
            selection_rationale=selection_rationale,
            runner_up_comparison=runner_up_comp,
            ranking_version=self.RANKING_VERSION,
            event_id=event.id,
            timestamp=event.created_at or datetime.now(timezone.utc),
        )

        result = ChatTherapistRecommendation(
            disclaimer=RECOMMENDATION_DISCLAIMER,
            recommendation=top_one,
            log=log,
        )
        event.recommendation_payload = result.model_dump(mode="json")
        return result
