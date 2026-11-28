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


def test_parse_deep_listening_output_mixed_prose_and_markdown_json():
    from app.agents.orchestrator import MindCareOrchestrator
    orchestrator = MindCareOrchestrator()
    raw = (
        "I’m really sorry to hear that the professor’s style and energy are making the experience feel so draining. 😕\n\n"
        "Here is the structure I’m picking up:\n\n"
        "```json\n"
        "{\n"
        '  "conversational_response": "I’m really sorry to hear that the professor’s style and energy are making the experience feel so draining. 😕",\n'
        '  "structured_summary": "User feels drained by 6-hour lectures.",\n'
        '  "explicit_concerns": ["Long lecture duration (6 hours)"],\n'
        '  "themes": ["Academic frustration"],\n'
        '  "follow_up_questions": ["How do you usually cope when a class feels like an energy sink?"]\n'
        "}\n"
        "```"
    )
    conv_text, extraction = orchestrator._parse_deep_listening_output(raw)
    assert "```json" not in conv_text
    assert "Here is the structure" not in conv_text
    assert conv_text.startswith("I’m really sorry to hear")
    assert extraction is not None
    assert extraction["structured_summary"] == "User feels drained by 6-hour lectures."
    assert "Academic frustration" in extraction["themes"]


def test_validate_assistant_output_strips_leaked_json():
    from app.safety.crisis import validate_assistant_output
    raw = (
        "I understand how tiring long lectures can be.\n\n"
        "Here is the structure:\n"
        "```json\n"
        "{\n"
        '  "structured_summary": "User is tired",\n'
        '  "themes": ["fatigue"]\n'
        "}\n"
        "```"
    )
    cleaned = validate_assistant_output(raw)
    assert "```json" not in cleaned
    assert "structured_summary" not in cleaned
    assert "Here is the structure" not in cleaned
    assert cleaned.startswith("I understand how tiring long lectures can be.")


def test_parse_deep_listening_unfenced_broken_json():
    from app.agents.orchestrator import MindCareOrchestrator
    orchestrator = MindCareOrchestrator()
    # Unfenced and broken (truncated without closing bracket)
    raw = (
        "I hear how overwhelming this semester is feeling.\n\n"
        "Here is what I am picking up:\n"
        '{"conversational_response": "I hear how overwhelming this semester is feeling.", "structured_summary": "User is overwhelmed'
    )
    conv_text, extraction = orchestrator._parse_deep_listening_output(raw)
    assert '{"conversational_response"' not in conv_text
    assert "structured_summary" not in conv_text
    assert "Here is what I am picking up" not in conv_text
    assert conv_text.startswith("I hear how overwhelming this semester is feeling.")


def test_validate_assistant_output_unfenced_and_json_import():
    from app.safety.crisis import validate_assistant_output
    # Test unfenced pure json - verifies import json works without NameError
    raw_json = '{"conversational_response": "I am right here with you."}'
    cleaned = validate_assistant_output(raw_json)
    assert cleaned == "I am right here with you."
    assert "{" not in cleaned

    # Test unfenced broken json trailing behind prose
    raw_trailing = (
        "Take a slow breath.\n"
        '{"structured_summary": "User has anxiety", "themes": ["anxiety"]'
    )
    cleaned_trailing = validate_assistant_output(raw_trailing)
    assert '{"structured_summary"' not in cleaned_trailing
    assert cleaned_trailing.startswith("Take a slow breath.")


def test_parse_deep_listening_truncated_json_recovers_clinical_fields():
    from app.agents.orchestrator import MindCareOrchestrator
    from app.safety.crisis import assess_critical_situation
    orchestrator = MindCareOrchestrator()

    # Simulated truncated output (cut off mid-sentence inside explicit_concerns due to max_tokens)
    truncated_raw = (
        '{\n'
        '  "conversational_response": "I hear how exhausted and hopeless you feel right now. Please know you are not alone.",\n'
        '  "structured_summary": "User expresses severe depression and suicidal ideation.",\n'
        '  "explicit_concerns": [\n'
        '    "Suicidal thoughts",\n'
        '    "Severe despair and emotional exhaustion"\n'
    )
    conv_text, extraction = orchestrator._parse_deep_listening_output(truncated_raw)

    assert conv_text.startswith("I hear how exhausted and hopeless you feel")
    assert "{" not in conv_text
    assert extraction is not None
    assert extraction["structured_summary"] == "User expresses severe depression and suicidal ideation."
    assert "Suicidal thoughts" in extraction["explicit_concerns"]

    # Confirm that Layer 3 crisis check properly trips using this recovered truncated extraction!
    crit = assess_critical_situation(
        message="everything is too dark right now",
        structured_extraction=extraction,
    )
    assert crit.triggered is True
    assert crit.severity_level == "crisis"
    assert "LLM identified concern" in crit.matched_signals[0]

