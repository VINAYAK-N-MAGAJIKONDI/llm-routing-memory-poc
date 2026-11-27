import json
import time
from typing import Dict, List
from app.schemas.models import TokenUsage
from app.providers.base import ProviderResponse


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def simulate_provider_response(
    provider: str,
    model: str,
    agent: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
) -> ProviderResponse:
    """
    Clearly marked development simulation response used ONLY when API keys
    are not configured or SIMULATION_MODE=true.
    """
    start = time.perf_counter()
    user_msg = messages[-1]["content"] if messages else ""
    lower = user_msg.lower()

    has_memory = "[retrieved memory context]" in system_prompt.lower()
    memory_note = ""
    if has_memory:
        for line in system_prompt.splitlines():
            if line.startswith("- ["):
                memory_note = f" I remember you mentioned: {line.split(':', 1)[-1].strip()[:120]}."
                break

    if agent == "lightweight_conversation":
        if any(g in lower for g in ["thank", "thanks"]):
            text = "[SIMULATED - Gateway/flint] You're welcome. I'm here whenever you want to talk or reflect."
        elif any(g in lower for g in ["morning", "afternoon", "evening"]):
            text = "[SIMULATED - Gateway/flint] Good day! How are you feeling right now?"
        else:
            text = "[SIMULATED - Gateway/flint] Hi! It's good to hear from you. What's on your mind today?"
    elif agent == "deep_listening":
        themes = []
        if any(k in lower for k in ["exam", "study", "college", "university", "grade"]):
            themes.append("academic_pressure")
        if any(k in lower for k in ["family", "parent", "friend", "relationship"]):
            themes.append("interpersonal_stress")
        if any(k in lower for k in ["sleep", "tired", "routine", "work", "overwhelm"]):
            themes.append("daily_functioning")
        if not themes:
            themes.append("emotional_processing")

        structured = {
            "conversational_response": (
                f"[SIMULATED - Gateway/nemotron] Thank you for sharing so openly.{memory_note} "
                "It sounds like you're carrying a lot right now, and it makes sense that this feels heavy. "
                "Which part of what you described has been weighing on you the most today?"
            ),
            "structured_summary": f"User shared a detailed personal narrative touching on {', '.join(themes)}.",
            "explicit_concerns": [user_msg[:140] + ("..." if len(user_msg) > 140 else "")],
            "themes": themes,
            "follow_up_questions": [
                "Which part of this situation feels most urgent or draining right now?"
            ],
        }
        text = json.dumps(structured)
    else:  # guided_reflection
        if any(k in lower for k in ["yes", "okay", "sure", "ready", "let's do it", "go ahead"]):
            text = (
                f"[SIMULATED - Gateway/llama] Great, let's take this one step at a time.{memory_note} "
                "When you notice that thought coming up, what is the exact sentence your mind tells you, "
                "and how strong is the emotion it brings up (0 to 10)?"
            )
        else:
            text = (
                f"[SIMULATED - Gateway/llama] I can walk you through a brief CBT-informed thought reflection "
                "exercise (this is a self-reflection tool, not professional therapy).{memory_note} "
                "We'll look at one situation, the automatic thought, and an alternative perspective. "
                "Would you like to try that together?"
            ).replace("{memory_note}", memory_note)

    latency_ms = round((time.perf_counter() - start) * 1000 + 45.0, 2)
    in_tok = _estimate_tokens(system_prompt + " " + " ".join(m.get("content", "") for m in messages))
    out_tok = _estimate_tokens(text)

    return ProviderResponse(
        text=text,
        provider=provider,
        model=model,
        token_usage=TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            usage_available=True,
            usage_source="simulated",
        ),
        latency_ms=latency_ms,
        simulation_mode=True,
        raw_metadata={"simulated": True},
    )
