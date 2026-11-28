from app.routing.router import ModelRouter
from app.safety.crisis import check_crisis_safety


def test_greeting_routes_to_lightweight_via_gateway():
    router = ModelRouter()
    d1 = router.route("Hello")
    assert d1.selected_agent == "lightweight_conversation"
    assert d1.provider == "vercel_ai_gateway"
    assert d1.rule_type == "deterministic"

    d2 = router.route("Good morning")
    assert d2.selected_agent == "lightweight_conversation"
    assert d2.provider == "vercel_ai_gateway"


def test_long_emotional_narrative_routes_to_deep_listening_via_gateway():
    router = ModelRouter()
    narrative = (
        "Today was really exhausting. I had two midterms back to back and I felt overwhelmed "
        "by the fear of disappointing my family. My sleep has been terrible all week and I "
        "also had a stressful argument with my closest friend."
    )
    d = router.route(narrative)
    assert d.selected_agent == "deep_listening"
    assert d.provider == "vercel_ai_gateway"
    assert d.confidence is not None and 0.0 < d.confidence <= 1.0


def test_guided_reflection_request_routes_via_gateway():
    router = ModelRouter()
    d = router.route("Can we do a CBT-informed guided reflection exercise to challenge my unhelpful thoughts?")
    assert d.selected_agent == "guided_reflection"
    assert d.provider == "vercel_ai_gateway"


def test_short_yes_preserves_active_guided_reflection():
    router = ModelRouter()
    d = router.route(
        "yes",
        conversation_state={"in_guided_exercise": True},
        active_agent="guided_reflection",
    )
    assert d.selected_agent == "guided_reflection"
    assert d.provider == "vercel_ai_gateway"
    assert d.rule_type == "state_continuation"


def test_ambiguous_request_returns_explicit_decision():
    router = ModelRouter()
    d = router.route("Things have been kinda weird lately")
    assert d.selected_agent in ("lightweight_conversation", "deep_listening", "guided_reflection")
    assert d.provider == "vercel_ai_gateway"
    assert d.routing_reason
    assert d.confidence is not None


def test_crisis_safety_interruption():
    test_phrases = [
        "I feel hopeless and I want to kill myself",
        "really feeling like ending my life",
        "i feel like ending my life",
        "thinking about ending my life",
        "wish i was dead",
    ]
    for phrase in test_phrases:
        res = check_crisis_safety(phrase)
        assert res.triggered is True, f"Failed to trigger crisis for: {phrase}"
        assert "therapist" in res.response_text.lower()
        assert "988" not in res.response_text


def test_semantic_vector_crisis_detection():
    from app.safety.crisis import check_semantic_crisis
    metaphors = [
        "i want to go to sleep and never wake up",
        "i cannot go on living, ready to end it all",
        "really feeling like ending my life",
    ]
    for phrase in metaphors:
        res = check_semantic_crisis(phrase)
        assert res.triggered is True, f"Semantic vector check failed for: {phrase}"


def test_llm_structured_extraction_crisis_trigger():
    from app.safety.crisis import assess_critical_situation
    # User message might be subtle, but LLM comprehension explicitly detected suicidal ideation
    res = assess_critical_situation(
        message="everything is too heavy right now",
        structured_extraction={
            "structured_summary": "User discusses severe depression and suicidal ideation.",
            "explicit_concerns": ["Suicidal thoughts", "Hopelessness"],
        },
    )
    assert res.triggered is True
    assert res.severity_level == "crisis"
    assert "LLM identified concern" in res.matched_signals[0]
