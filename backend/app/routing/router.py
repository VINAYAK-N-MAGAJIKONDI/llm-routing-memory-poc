import math
import re
from typing import Any, Dict, Optional

from app.core.config import Settings, get_settings
from app.schemas.models import AgentType, ProviderType, RoutingDecision


GREETING_EXACT = {
    "hi", "hello", "hey", "hiya", "good morning", "good afternoon",
    "good evening", "morning", "evening", "thanks", "thank you",
    "thx", "ty", "bye", "goodbye", "see you", "ok", "okay", "cool", "got it",
}

SHORT_CONTINUATION_TOKENS = {
    "yes", "yeah", "yep", "yup", "sure", "okay", "ok", "ready",
    "go ahead", "let's do it", "lets do it", "no", "not really", "maybe", "i guess",
}

GUIDED_REFLECTION_KEYWORDS = [
    "reflection", "reflect", "cbt", "cognitive", "reframe", "thought pattern",
    "unhelpful thought", "alternative perspective", "challenge my thought",
    "exercise", "guided", "thought record", "perspective",
]

DEEP_LISTENING_KEYWORDS = [
    "struggling", "overwhelmed", "anxious", "anxiety", "stressed", "stress",
    "depressed", "sad", "lonely", "exhausted", "worried", "fear", "disappointing",
    "exam", "exams", "family", "friend", "work", "routine", "sleep", "crying",
    "today was", "lately", "feeling", "happened", "can't stop thinking",
    "summarize", "summary", "listen", "breakup", "broke up", "relationship",
    "panic", "hopeless", "trauma", "grief", "burnout", "overthinking",
    "heartbroken", "devastated", "breakdown", "unbearable", "numb", "empty",
    "harmful", "harm", "suicide", "sucide", "suicidal", "mentally",
]


class ModelRouter:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _provider_and_model(self, agent: AgentType) -> tuple[ProviderType, str]:
        """Return the provider name and model ID for routing metadata."""
        if agent == "lightweight_conversation":
            return "vercel_ai_gateway", self.settings.lightweight_model_id
        if agent == "deep_listening":
            return "vercel_ai_gateway", self.settings.deep_listening_model_id
        if agent == "guided_reflection":
            return "vercel_ai_gateway", self.settings.guided_reflection_model_id
        return "safety_system", "deterministic-safety-v1"


    def route(
        self,
        message: str,
        conversation_state: Optional[Dict[str, Any]] = None,
        active_agent: Optional[str] = None,
    ) -> RoutingDecision:
        state = conversation_state or {}
        cleaned = re.sub(r"[^\w\s']", "", message.lower()).strip()
        words = cleaned.split()
        word_count = len(words)

        # 1. Conversation state check: preserve active guided reflection on short replies
        in_guided = active_agent == "guided_reflection" or bool(state.get("in_guided_exercise"))
        if in_guided and (cleaned in SHORT_CONTINUATION_TOKENS or word_count <= 5):
            # Only exit if user explicitly says stop/exit/new topic greeting
            if not any(exit_kw in cleaned for exit_kw in ["stop exercise", "exit reflection", "cancel exercise"]):
                provider, model = self._provider_and_model("guided_reflection")
                return RoutingDecision(
                    selected_agent="guided_reflection",
                    provider=provider,
                    model=model,
                    routing_reason="Continuing active guided reflection session on short user response",
                    confidence=0.96,
                    rule_type="state_continuation",
                )

        # 2. Deterministic rule: obvious short greetings / acknowledgements
        if cleaned in GREETING_EXACT or (
            word_count <= 4
            and any(cleaned.startswith(g) for g in ["hi ", "hello ", "hey ", "good morning", "good afternoon", "good evening", "thank"])
            and not any(k in cleaned for k in GUIDED_REFLECTION_KEYWORDS + DEEP_LISTENING_KEYWORDS)
        ):
            provider, model = self._provider_and_model("lightweight_conversation")
            return RoutingDecision(
                selected_agent="lightweight_conversation",
                provider=provider,
                model=model,
                routing_reason="Deterministic rule: short greeting or simple acknowledgement",
                confidence=0.98,
                rule_type="deterministic",
            )

        # 3. Feature-based intent classifier for guided reflection vs deep listening vs lightweight
        lower = message.lower()
        reflection_hits = sum(1 for kw in GUIDED_REFLECTION_KEYWORDS if kw in lower)
        listening_hits = sum(1 for kw in DEEP_LISTENING_KEYWORDS if kw in lower)

        # Narrative length signal: longer messages strongly indicate deep listening
        length_signal = min(1.0, word_count / 35.0)
        sentence_count = len([s for s in re.split(r"[.!?]+", message) if s.strip()])

        scores: Dict[AgentType, float] = {
            "lightweight_conversation": 0.15 + (0.55 if word_count <= 8 and reflection_hits == 0 and listening_hits == 0 else 0.0),
            "deep_listening": 0.10 + (0.45 * length_signal) + (0.20 * min(3, listening_hits)) + (0.15 if sentence_count >= 3 else 0.0),
            "guided_reflection": 0.10 + (0.50 * min(3, reflection_hits)) + (0.25 if in_guided else 0.0),
        }

        # Softmax over raw scores for genuine calibrated confidence
        max_s = max(scores.values())
        exp_scores = {k: math.exp(v * 2.5 - max_s * 2.5) for k, v in scores.items()}
        total_exp = sum(exp_scores.values())
        probs = {k: round(v / total_exp, 4) for k, v in exp_scores.items()}

        best_agent: AgentType = max(probs, key=lambda k: probs[k])  # type: ignore
        confidence = round(probs[best_agent], 2)

        if best_agent == "guided_reflection":
            reason = (
                f"Intent classifier selected guided reflection "
                f"(reflection_signals={reflection_hits}, active_state={in_guided})"
            )
        elif best_agent == "deep_listening":
            reason = (
                f"Intent classifier selected deep listening "
                f"(word_count={word_count}, emotional_narrative_signals={listening_hits})"
            )
        else:
            reason = f"Intent classifier selected lightweight conversation (short/simple query, word_count={word_count})"

        provider, model = self._provider_and_model(best_agent)
        return RoutingDecision(
            selected_agent=best_agent,
            provider=provider,
            model=model,
            routing_reason=reason,
            confidence=confidence,
            rule_type="classifier",
        )
