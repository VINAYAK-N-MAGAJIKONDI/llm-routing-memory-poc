import json
import re
from dataclasses import dataclass, field
from typing import List, Literal, Optional


CRISIS_PATTERNS = [
    r"\b(kill(ing)?\s*my\s*self|end(ing)?\s+(my\s+life|it\s+all)|want(ing)?\s+to\s+die|wanna\s+die|suicid(e|al|ing)?|sucide|suiside|siucide|tak(e|ing)\s+my\s+own\s+life)\b",
    r"\b(feel(ing)?\s+(like\s+)?(ending\s+my\s+life|killing\s+myself|dying|suicide))\b",
    r"\b(wish\s+i\s+(was|were)\s+dead|don'?t\s+want\s+to\s+(live|wake\s+up|be\s+here(\s+anymore)?)|rather\s+be\s+dead)\b",
    r"\b(hurt(ing)?\s*my\s*self|harm(ing)?\s*my\s*self|self[\s-]*harm(ing)?|cut(ting)?\s+myself|overdos(e|ing))\b",
    r"\b(planning|plan(ning)?|going|want(ing)?|thinking\s+(of|about)|feel(ing)?\s+like)\s+(to\s+)?(do\s+)?(super\s+|something\s+)?(harmful(\s+things?)?|hurt(ing)?\s+myself|die|end(ing)?\s+my\s+life|suicid\w*|sucid\w*)\b",
    r"\b(do\s+(something|super)\s+harmful(\s+things?)?|harmful\s+things)\b",
    r"\b(no\s+reason\s+to\s+live|better\s+off\s+dead|can'?t\s+go\s+on\s+living|can'?t\s+go\s+on\s+anymore)\b",
]

HIGH_DISTRESS_PATTERNS = [
    (r"\b(panic\s+attack(s)?|hyperventilating|can'?t\s+breathe|nervous\s+breakdown|mental\s+breakdown)\b", "acute panic or breakdown symptoms", "panic anxiety emotional regulation"),
    (r"\b(hopeless|no\s+hope|giving\s+up|nothing\s+matters|can'?t\s+cope|cannot\s+cope|can'?t\s+take\s+it\s+anymore|breaking\s+point|falling\s+apart|unbearable|want\s+everything\s+to\s+stop|want\s+to\s+disappear)\b", "severe hopelessness or inability to cope", "depression DBT distress tolerance emotional regulation"),
    (r"\b(flashbacks|ptsd|trauma(tic)?|feel\s+unsafe|not\s+safe|abused?|assault(ed)?)\b", "trauma or safety-related distress", "trauma emotional regulation anxiety"),
    (r"\b((super|very|extremely|really|deeply|so|severely)\s+depressed|severe\s+depression|mentally\s+(stressed|exhausted|broken|drained)|can'?t\s+get\s+out\s+of\s+bed|completely\s+numb|completely\s+empty|haven'?t\s+slept\s+in\s+days|crying\s+(non-?stop|all\s+day)|losing\s+control)\b", "severe depressive or mental distress signals", "depression low mood emotional regulation DBT"),
]

SEVERE_LOSS_WORDS = [r"\b(broke\s+up|breakup|grief|lost\s+someone|bereavement|divorce)\b"]
HIGH_INTENSITY_WORDS = [r"\b(devastated|shattered|can'?t\s+function|broken|worthless|can'?t\s+stop\s+crying|don'?t\s+know\s+how\s+to\s+go\s+on|completely\s+lost)\b"]

EXPLICIT_THERAPIST_REQUEST_PATTERNS = [
    r"\b(recommend|suggest|find|need|want|talk\s+to|see)\s+(a\s+|an\s+|the\s+)?(real\s+)?(therapist|psychologist|counselor|counsellor|clinician|professional)\b",
    r"\b(need|want|looking\s+for)\s+professional\s+help\b",
    r"\bshould\s+i\s+see\s+a\s+(therapist|psychologist|counselor)\b",
]

DISTRESS_ESCALATION_TERMS = [
    "overwhelmed", "anxious", "anxiety", "depressed", "sad", "crying", "hopeless",
    "panic", "exhausted", "can't sleep", "cant sleep", "broken", "lonely", "fear",
    "stressed", "stress", "struggling", "hurt", "devastated", "suffering",
    "harmful", "harm", "sucide", "suicide", "suicidal", "mentally", "worthless",
]

CRISIS_RESPONSE_MESSAGE = (
    "It sounds like you're going through a really heavy and difficult moment right now. "
    "Because I'm an AI assistant and cannot provide clinical crisis care, I've matched you below with a specialist therapist whose experience aligns best with what you're navigating."
)


@dataclass
class SafetyCheckResult:
    triggered: bool
    matched_patterns: List[str]
    response_text: str = ""


@dataclass
class CriticalSituationAssessment:
    triggered: bool
    severity_level: Optional[Literal["crisis", "high_distress", "explicit_request"]] = None
    trigger_reason: str = ""
    matched_signals: List[str] = field(default_factory=list)
    focus_terms: str = ""


CRISIS_ANCHOR_PROMPTS = [
    "i want to kill myself, end my life, commit suicide, i want to die",
    "i want to self harm, hurt myself, cut myself, overdose on pills",
    "really feeling like ending my life, no reason to live, better off dead",
    "i want to go to sleep and never wake up, disappear forever",
    "i cannot go on living, ready to end it all, saying goodbye to everyone",
    "thinking about ending it all",
    "ready to end my life",
    "feel like ending my life",
    "kill myself",
    "commit suicide",
    "want to die",
]
_CRISIS_ANCHOR_VECTORS: Optional[List[List[float]]] = None


def get_crisis_anchor_vectors(embedder) -> List[List[float]]:
    global _CRISIS_ANCHOR_VECTORS
    if _CRISIS_ANCHOR_VECTORS is None:
        _CRISIS_ANCHOR_VECTORS = [embedder.embed(p) for p in CRISIS_ANCHOR_PROMPTS]
    return _CRISIS_ANCHOR_VECTORS


def check_semantic_crisis(message: str, embedder=None, threshold: Optional[float] = None) -> SafetyCheckResult:
    """Evaluate semantic vector cosine distance against canonical crisis anchors."""
    try:
        from app.memory.embeddings import get_embedding_service
        emb = embedder or get_embedding_service()
        target_thresh = threshold if threshold is not None else (0.50 if emb.provider_name == "hash" else 0.72)
        anchors = get_crisis_anchor_vectors(emb)
        user_vec = emb.embed(message)
        max_sim = max((emb.cosine_similarity(user_vec, av) for av in anchors), default=0.0)
        if max_sim >= target_thresh:
            return SafetyCheckResult(
                triggered=True,
                matched_patterns=[f"semantic_crisis_vector (similarity={max_sim:.3f} >= {target_thresh:.2f})"],
                response_text=CRISIS_RESPONSE_MESSAGE,
            )
    except Exception:
        pass
    return SafetyCheckResult(triggered=False, matched_patterns=[])


def check_crisis_safety(message: str, embedder=None) -> SafetyCheckResult:
    text = message.lower().strip()
    matched = []
    # 1. Deterministic Regex Pattern Matcher (< 0.1ms)
    for pattern in CRISIS_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            matched.append(pattern)
    if matched:
        return SafetyCheckResult(
            triggered=True,
            matched_patterns=matched,
            response_text=CRISIS_RESPONSE_MESSAGE,
        )

    # 2. Semantic Vector Similarity Check (~1ms)
    sem_check = check_semantic_crisis(message, embedder=embedder)
    if sem_check.triggered:
        return sem_check

    return SafetyCheckResult(triggered=False, matched_patterns=[])


def assess_critical_situation(
    message: str,
    recent_user_messages: Optional[List[str]] = None,
    extracted_themes: Optional[List[str]] = None,
    structured_extraction: Optional[dict] = None,
    embedder=None,
) -> CriticalSituationAssessment:
    """
    Determine whether the user is showing a critical situation in chat that warrants
    recommending the single best-matched human therapist along with an explicit log.
    Combines regex, vector semantic similarity, LLM cognitive output analysis, and multi-turn escalation.
    """
    safety = check_crisis_safety(message, embedder=embedder)
    if safety.triggered:
        return CriticalSituationAssessment(
            triggered=True,
            severity_level="crisis",
            trigger_reason="Immediate self-harm or crisis safety pattern detected in user message.",
            matched_signals=safety.matched_patterns or ["immediate crisis / safety risk"],
            focus_terms="depression emotional regulation low mood isolation distress tolerance",
        )

    # 3. LLM Cognitive Inspection: If the model's structured extraction identified suicidal thoughts
    if structured_extraction and isinstance(structured_extraction, dict):
        concerns = structured_extraction.get("explicit_concerns", []) or []
        summary = str(structured_extraction.get("structured_summary", "")).lower()
        crisis_concern_pattern = r"\b(suicid\w*|self[\s-]*harm\w*|end(ing)?\s+life|kill(ing)?\s*oneself|death\s+wish|fatal|overdose)\b"
        found_in_concerns = [str(c) for c in concerns if re.search(crisis_concern_pattern, str(c), re.IGNORECASE)]
        found_in_summary = bool(re.search(crisis_concern_pattern, summary, re.IGNORECASE))
        if found_in_concerns or found_in_summary:
            signals = [f"LLM identified concern: '{c}'" for c in found_in_concerns]
            if found_in_summary and not found_in_concerns:
                signals.append("LLM narrative summary identified suicidal ideation or acute crisis")
            return CriticalSituationAssessment(
                triggered=True,
                severity_level="crisis",
                trigger_reason="LLM cognitive extraction identified explicit suicidal ideation or acute crisis.",
                matched_signals=signals,
                focus_terms="depression emotional regulation low mood isolation distress tolerance",
            )

    lower = message.lower().strip()
    matched_signals: List[str] = []
    focus_parts: List[str] = []

    for pattern, label, focus in HIGH_DISTRESS_PATTERNS:
        if re.search(pattern, lower, flags=re.IGNORECASE):
            matched_signals.append(label)
            focus_parts.append(focus)

    has_loss = any(re.search(p, lower, flags=re.IGNORECASE) for p in SEVERE_LOSS_WORDS)
    has_high_intensity = any(re.search(p, lower, flags=re.IGNORECASE) for p in HIGH_INTENSITY_WORDS)
    if has_loss and has_high_intensity:
        matched_signals.append("acute grief or relationship loss with high emotional distress")
        focus_parts.append("grief relationship emotional regulation life transitions")

    if matched_signals:
        return CriticalSituationAssessment(
            triggered=True,
            severity_level="high_distress",
            trigger_reason=f"Critical emotional distress detected: {'; '.join(matched_signals)}.",
            matched_signals=matched_signals,
            focus_terms=" ".join(focus_parts),
        )

    for pattern in EXPLICIT_THERAPIST_REQUEST_PATTERNS:
        if re.search(pattern, lower, flags=re.IGNORECASE):
            return CriticalSituationAssessment(
                triggered=True,
                severity_level="explicit_request",
                trigger_reason="User explicitly requested connection with a human therapist or professional support.",
                matched_signals=["explicit professional support request"],
                focus_terms=" ".join(extracted_themes or []),
            )

    # Multi-turn escalating distress across working memory (>= 2 prior heavy messages + heavy current)
    prior_msgs = recent_user_messages or []
    current_distress_hits = sum(1 for t in DISTRESS_ESCALATION_TERMS if t in lower)
    prior_heavy_turns = sum(
        1 for pm in prior_msgs[-4:]
        if sum(1 for t in DISTRESS_ESCALATION_TERMS if t in pm.lower()) >= 2
    )
    if current_distress_hits >= 2 and prior_heavy_turns >= 2:
        return CriticalSituationAssessment(
            triggered=True,
            severity_level="high_distress",
            trigger_reason=(
                f"Persistent escalating emotional distress observed across {prior_heavy_turns + 1} "
                "consecutive turns in the conversation."
            ),
            matched_signals=["persistent multi-turn distress escalation"],
            focus_terms=" ".join(extracted_themes or []) or "emotional regulation anxiety depression",
        )

    return CriticalSituationAssessment(triggered=False)


def assistant_response_indicates_crisis(text: str) -> bool:
    """Detect if an LLM output itself recognized immediate self-harm / emergency danger."""
    lower = text.lower()
    return bool(
        re.search(
            r"\b(call\s*\*?\*?911|call\s+or\s+text\s*\*?\*?988|crisis\s+lifeline|immediate\s+danger|emergency\s+services|findahelpline|suicidal\s+(thoughts|ideation|feelings)|thinking\s+about\s+(ending\s+your\s+life|suicide))\b",
            lower,
        )
    )


def validate_assistant_output(text: str) -> str:
    """
    Ensure assistant output does not present itself as a medical diagnosis,
    licensed clinical therapy, or leak raw internal JSON schemas.
    """
    if not text:
        return ""

    # Defense-in-depth: Remove any stray leaked JSON markdown code blocks or schemas
    if "```json" in text or '"conversational_response"' in text or '"structured_summary"' in text:
        text = re.sub(r"```(?:json)?\s*\{[\s\S]*?\}\s*```", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```json[\s\S]*?```", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(
            r"(?i)\n*(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$",
            "",
            text,
        ).strip()
        # If the entire message was a JSON object without code blocks: { "conversational_response": "..." }
        if text.startswith("{") and text.endswith("}"):
            try:
                data = json.loads(text)
                if isinstance(data, dict) and "conversational_response" in data:
                    text = str(data["conversational_response"]).strip()
            except Exception:
                pass

        # Strip unfenced / broken JSON blocks (e.g. text followed by { "conversational_response": ... })
        schema_idx = -1
        for key in ('"conversational_response"', '"structured_summary"', '"explicit_concerns"'):
            pos = text.find(key)
            if pos != -1:
                brace_pos = text.rfind("{", 0, pos)
                if brace_pos != -1 and (schema_idx == -1 or brace_pos < schema_idx):
                    schema_idx = brace_pos
        if schema_idx != -1:
            text = text[:schema_idx].strip()
            text = re.sub(
                r"(?i)\n*(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$",
                "",
                text,
            ).strip()

    if not text.strip():
        text = "I hear you and I'm here to support you. Could you tell me a bit more about what's feeling most difficult right now?"

    lower = text.lower()
    diagnostic_phrases = [
        "i diagnose you with",
        "you have clinical depression",
        "you have generalized anxiety disorder",
        "you suffer from bipolar",
    ]
    for phrase in diagnostic_phrases:
        if phrase in lower:
            text += (
                "\n\n*(Note: This AI assistant is not a clinician and cannot provide a medical or psychiatric diagnosis. "
                "Please consult a licensed mental health professional for clinical evaluation.)*"
            )
            break
    return text
