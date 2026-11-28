import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("mindcare.orchestrator")

from google.adk.agents import Agent as AdkAgent
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.orm_models import (
    ConversationORM,
    MessageORM,
    ModelExecutionLogORM,
)
from app.memory.manager import MemoryManager
from app.providers.base import ProviderError, ProviderResponse
from app.providers.registry import ProviderRegistry
from app.providers.simulator import simulate_provider_response
from app.recommendations.engine import TherapistRecommendationEngine
from app.routing.router import ModelRouter
from app.safety.crisis import (
    CRISIS_RESPONSE_MESSAGE,
    assess_critical_situation,
    assistant_response_indicates_crisis,
    check_crisis_safety,
    validate_assistant_output,
)
from app.schemas.models import (
    ChatRequest,
    ChatResponse,
    ChatTherapistRecommendation,
    ExecutionMetadata,
    MemoryRetrievalSummary,
    RoutingDecision,
    TokenUsage,
)


AGENT_SYSTEM_PROMPTS: Dict[str, str] = {
    "lightweight_conversation": (
        "You are a calm, warm mental-wellness support assistant. "
        "Respond concisely and naturally to greetings, acknowledgements, and simple questions. "
        "Do not diagnose or offer clinical therapy."
    ),
    "deep_listening": (
        "You are an empathetic wellness assistant in Deep Listening mode supporting someone sharing personal experiences or emotional concerns. "
        "Never produce a psychiatric diagnosis or claim to be a licensed therapist. "
        "CRITICAL FORMATTING INSTRUCTION: You must respond ONLY with a single valid, parseable JSON object. "
        "Do NOT include any introductory greetings, conversational text, markdown formatting, commentary, or explanation outside the JSON object. "
        "Do NOT write 'Here is what I am picking up' or any other prose before or after the JSON. "
        "Place your warm, compassionate, empathetic conversational response spoken directly to the user entirely inside the 'conversational_response' field. "
        "Required JSON schema:\n"
        "{\n"
        '  "conversational_response": "Your compassionate, empathetic message spoken directly to the user",\n'
        '  "structured_summary": "1-2 sentence objective clinical-style summary of their situation",\n'
        '  "explicit_concerns": ["List of specific pain points or stressors mentioned"],\n'
        '  "themes": ["List of emotional or situational themes e.g. academic_stress, burnout"],\n'
        '  "follow_up_questions": ["1-2 gentle open-ended exploratory questions"]\n'
        "}"
    ),
    "guided_reflection": (
        "You are an assistant in Guided Reflection mode (CBT-informed self-reflection). "
        "You are NOT a licensed therapist and must NOT claim to deliver professional therapy. "
        "Before starting an exercise, briefly explain its purpose and ask for the user's agreement. "
        "Ask only ONE thoughtful question at a time to help explore situations, thoughts, emotions, and alternative perspectives."
    ),
}


def build_adk_agent_tree(settings: Settings) -> AdkAgent:
    """Define the Google ADK agent hierarchy for MindCare orchestration."""
    lightweight_agent = AdkAgent(
        name="lightweight_conversation",
        model=settings.lightweight_model_id,
        description="Handles greetings, acknowledgements, and brief conversational turns.",
        instruction=AGENT_SYSTEM_PROMPTS["lightweight_conversation"],
    )
    deep_listening_agent = AdkAgent(
        name="deep_listening",
        model=settings.deep_listening_model_id,
        description="Handles long-form personal narratives, emotional listening, and structured extraction.",
        instruction=AGENT_SYSTEM_PROMPTS["deep_listening"],
    )
    guided_reflection_agent = AdkAgent(
        name="guided_reflection",
        model=settings.guided_reflection_model_id,
        description="Handles CBT-informed guided self-reflection, one question at a time.",
        instruction=AGENT_SYSTEM_PROMPTS["guided_reflection"],
    )
    root_orchestrator = AdkAgent(
        name="mindcare_root_orchestrator",
        model=settings.lightweight_model_id,
        description="Root MindCare orchestrator coordinating specialized wellness agents.",
        instruction="Coordinate routing between lightweight_conversation, deep_listening, and guided_reflection.",
        sub_agents=[lightweight_agent, deep_listening_agent, guided_reflection_agent],
    )
    return root_orchestrator



class MindCareOrchestrator:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.adk_root = build_adk_agent_tree(self.settings)
        self.router = ModelRouter(self.settings)
        self.registry = ProviderRegistry(self.settings)
        self.memory_manager = MemoryManager(self.settings)
        self.rec_engine = TherapistRecommendationEngine(self.settings)

    def _build_system_prompt(self, agent: str, memory_summary: MemoryRetrievalSummary) -> str:
        base = AGENT_SYSTEM_PROMPTS[agent]
        if memory_summary.memories:
            mem_lines = ["\n\n[Retrieved Memory Context]"]
            for m in memory_summary.memories:
                mem_lines.append(
                    f"- [{m.memory_type.upper()} | {m.source_label} | score={m.combined_score}]: {m.content}"
                )
            base += "\n".join(mem_lines)
        return base

    def _parse_deep_listening_output(self, raw_text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        if not raw_text or not raw_text.strip():
            return raw_text, None

        cleaned = raw_text.strip()
        data: Optional[Dict[str, Any]] = None
        preceding_text: str = ""

        # Strategy 1: The response starts with a markdown code fence or is pure JSON
        if cleaned.startswith("```"):
            fence_match = re.search(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned, flags=re.IGNORECASE)
            if fence_match:
                candidate = fence_match.group(1).strip()
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        data = parsed
                except Exception:
                    pass

        if data is None:
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                pass

        # Strategy 2: Embedded JSON code block inside conversational prose: e.g.
        # "Some prose text...\n\nHere is the structure:\n```json\n{...}\n```"
        if data is None:
            match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw_text, flags=re.IGNORECASE)
            if match:
                candidate = match.group(1).strip()
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        data = parsed
                        preceding_text = raw_text[:match.start()].strip()
                except Exception:
                    pass

        # Strategy 3: Raw curly-brace JSON object embedded in text: e.g.
        # "Some text... \n{ "conversational_response": "...", ... }"
        if data is None:
            start_idx = raw_text.find("{")
            end_idx = raw_text.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                candidate = raw_text[start_idx : end_idx + 1].strip()
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        data = parsed
                        preceding_text = raw_text[:start_idx].strip()
                except Exception:
                    pass

        # Strip any trailing transition phrases from preceding_text (e.g. "Here is what I'm picking up:")
        cleaned_preceding = re.sub(
            r"(?i)\n*(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$",
            "",
            preceding_text,
        ).strip()

        if data is not None:
            structured_extraction = {
                "structured_summary": data.get("structured_summary"),
                "explicit_concerns": data.get("explicit_concerns", []),
                "themes": data.get("themes", []),
                "follow_up_questions": data.get("follow_up_questions", []),
            }

            # 1. Use conversational_response if available and non-empty
            conv_resp = str(data.get("conversational_response") or "").strip()
            if conv_resp:
                return conv_resp, structured_extraction

            # 2. If conversational_response was empty, use preceding text
            if cleaned_preceding:
                return cleaned_preceding, structured_extraction

            # 3. Fallback to structured_summary
            if structured_extraction.get("structured_summary"):
                return str(structured_extraction["structured_summary"]), structured_extraction

        # Strategy 3.5: Truncated JSON Field Recovery
        # If the output was cut off mid-stream (e.g. hit max_tokens without closing quotes/brackets),
        # extract whichever fields were successfully emitted so clinical extraction is not lost.
        if data is None and ('"conversational_response"' in raw_text or '"structured_summary"' in raw_text):
            partial_extraction: Dict[str, Any] = {}

            # Extract structured_summary even if unclosed
            m_sum = re.search(r'"structured_summary"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|$)', raw_text)
            if m_sum and m_sum.group(1).strip():
                try:
                    partial_extraction["structured_summary"] = m_sum.group(1).encode().decode('unicode_escape', errors='ignore').strip()
                except Exception:
                    partial_extraction["structured_summary"] = m_sum.group(1).strip()

            # Extract explicit_concerns array even if unclosed
            m_conc = re.search(r'"explicit_concerns"\s*:\s*\[([\s\S]*?)(?:\]|$)', raw_text)
            if m_conc:
                conc_items = re.findall(r'"((?:[^"\\]|\\.)*)"', m_conc.group(1))
                if conc_items:
                    partial_extraction["explicit_concerns"] = [i.strip() for i in conc_items if i.strip()]

            # Extract themes array even if unclosed
            m_thm = re.search(r'"themes"\s*:\s*\[([\s\S]*?)(?:\]|$)', raw_text)
            if m_thm:
                thm_items = re.findall(r'"((?:[^"\\]|\\.)*)"', m_thm.group(1))
                if thm_items:
                    partial_extraction["themes"] = [i.strip() for i in thm_items if i.strip()]

            # Extract conversational_response even if unclosed
            m_resp = re.search(r'"conversational_response"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|$)', raw_text)
            conv_resp = ""
            if m_resp and m_resp.group(1).strip():
                try:
                    conv_resp = m_resp.group(1).encode().decode('unicode_escape', errors='ignore').strip()
                except Exception:
                    conv_resp = m_resp.group(1).strip()

            if conv_resp or partial_extraction:
                structured_extraction = {
                    "structured_summary": partial_extraction.get("structured_summary"),
                    "explicit_concerns": partial_extraction.get("explicit_concerns", []),
                    "themes": partial_extraction.get("themes", []),
                    "follow_up_questions": [],
                }
                user_text = (
                    conv_resp
                    or cleaned_preceding
                    or structured_extraction.get("structured_summary")
                    or "I hear you and I'm listening. Could you share a bit more about what's feeling heaviest right now?"
                )
                return user_text, structured_extraction

        # Strategy 4: Fallback if JSON was completely unparseable or malformed:
        # Strictly scrub any leaked markdown code block or unfenced JSON from raw_text so user NEVER sees raw JSON!
        scrubbed = re.sub(r"```(?:json)?\s*\{[\s\S]*?\}\s*```", "", raw_text, flags=re.IGNORECASE).strip()
        scrubbed = re.sub(r"```json[\s\S]*?```", "", scrubbed, flags=re.IGNORECASE).strip()
        scrubbed = re.sub(
            r"(?i)\n*(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$",
            "",
            scrubbed,
        ).strip()

        # Strip unfenced / broken JSON blocks (e.g. text followed by { "conversational_response": ... })
        schema_idx = -1
        for key in ('"conversational_response"', '"structured_summary"', '"explicit_concerns"', '"themes"', '"follow_up_questions"'):
            pos = scrubbed.find(key)
            if pos != -1:
                brace_pos = scrubbed.rfind("{", 0, pos)
                if brace_pos != -1 and (schema_idx == -1 or brace_pos < schema_idx):
                    schema_idx = brace_pos
        if schema_idx != -1:
            scrubbed = scrubbed[:schema_idx].strip()
            scrubbed = re.sub(
                r"(?i)\n*(?:here\s+is\s+(?:the\s+structure|what|the\s+breakdown|a\s+summary|the\s+json)[\s\S]*?:?\s*)$",
                "",
                scrubbed,
            ).strip()

        if scrubbed:
            return scrubbed, None

        return "I hear you and I'm listening. Could you tell me a bit more about what feels heaviest right now?", None

    async def handle_chat(
        self,
        db: AsyncSession,
        req: ChatRequest,
        user_id: str,
    ) -> ChatResponse:
        req_start = time.perf_counter()

        # 1. Load or create conversation (Working Memory)
        conv: Optional[ConversationORM] = None
        working_msgs: List[MessageORM] = []
        if req.conversation_id:
            conv, working_msgs = await self.memory_manager.get_working_memory(db, req.conversation_id, user_id)

        if conv is None:
            conv = ConversationORM(
                user_id=user_id,
                title=req.message.strip()[:60] or "New Conversation",
                active_agent="lightweight_conversation",
                conversation_state={},
            )
            db.add(conv)
            await db.flush()

        # Save incoming user message
        user_msg = MessageORM(
            conversation_id=conv.id,
            user_id=user_id,
            role="user",
            content=req.message,
        )
        db.add(user_msg)
        await db.flush()

        # 2. Safety & Crisis Check (deterministic, never relies solely on LLM)
        safety = check_crisis_safety(req.message)
        if safety.triggered:
            total_ms = round((time.perf_counter() - req_start) * 1000, 2)
            routing_decision = RoutingDecision(
                selected_agent="crisis_safety",
                provider="safety_system",
                model="deterministic-safety-v1",
                routing_reason="Urgent self-harm or crisis safety pattern detected",
                confidence=1.0,
                rule_type="safety",
            )
            token_usage = TokenUsage(usage_available=False, usage_source="unavailable")
            empty_mem = MemoryRetrievalSummary(
                retrieval_needed=False,
                retrieval_reason="Bypassed historical retrieval due to immediate safety interruption.",
                memories_retrieved_count=0,
                memories_included_count=0,
                retrieval_latency_ms=0.0,
            )
            assistant_msg = MessageORM(
                conversation_id=conv.id,
                user_id=user_id,
                role="assistant",
                content=safety.response_text,
                selected_agent="crisis_safety",
                selected_provider="safety_system",
                selected_model="deterministic-safety-v1",
                routing_reason=routing_decision.routing_reason,
                latency_ms=total_ms,
            )
            db.add(assistant_msg)
            await db.flush()
            await self.memory_manager.log_retrieval(
                db=db,
                user_id=user_id,
                conversation_id=conv.id,
                message_id=assistant_msg.id,
                query=req.message,
                summary=empty_mem,
            )
            therapist_rec = await self.rec_engine.recommend_one_for_chat(
                db=db,
                user_id=user_id,
                conversation_id=conv.id,
                message_id=assistant_msg.id,
                user_message=req.message,
                severity_level="crisis",
                trigger_reason="Immediate self-harm or crisis safety pattern detected in user message.",
                matched_signals=["immediate crisis / safety risk"],
                focus_terms="depression emotional regulation low mood isolation distress tolerance",
            )
            db.add(
                ModelExecutionLogORM(
                    user_id=user_id,
                    conversation_id=conv.id,
                    message_id=assistant_msg.id,
                    agent="crisis_safety",
                    provider="safety_system",
                    model="deterministic-safety-v1",
                    routing_reason=routing_decision.routing_reason,
                    routing_confidence=1.0,
                    latency_ms=total_ms,
                    total_request_latency_ms=total_ms,
                )
            )
            await db.commit()
            return ChatResponse(
                conversation_id=conv.id,
                message_id=assistant_msg.id,
                response=safety.response_text,
                execution=ExecutionMetadata(
                    agent="crisis_safety",
                    provider="safety_system",
                    model="deterministic-safety-v1",
                    routing_decision=routing_decision,
                    token_usage=token_usage,
                    model_latency_ms=0.0,
                    memory_retrieval_latency_ms=0.0,
                    total_request_latency_ms=total_ms,
                    safety_triggered=True,
                ),
                memory_retrieval=empty_mem,
                therapist_recommendation=therapist_rec,
                conversation_state=conv.conversation_state,
                created_at=assistant_msg.created_at,
            )

        # 3. Intelligent Model Routing
        routing = self.router.route(
            message=req.message,
            conversation_state=conv.conversation_state,
            active_agent=conv.active_agent,
        )

        # 4. Selective Memory Retrieval
        memory_summary = await self.memory_manager.retrieve(
            db=db,
            user_id=user_id,
            conversation_id=conv.id,
            query=req.message,
            agent=routing.selected_agent,
            consent_to_memory=req.consent_to_memory,
        )

        # 5. Build Model Context (Working Memory + Retrieved Memories)
        system_prompt = self._build_system_prompt(routing.selected_agent, memory_summary)
        context_messages: List[Dict[str, str]] = [
            {"role": m.role, "content": m.content}
            for m in working_msgs
            if m.role in ("user", "assistant") and (m.content or "").strip()
        ]
        context_messages.append({"role": "user", "content": req.message})

        # 6. Execute Selected Provider with Explicit Fallback Handling
        # The registry.get() accepts the agent name and resolves to the correct
        # VercelAIGatewayProvider instance for that agent.
        primary_provider = self.registry.get(routing.selected_agent)
        provider_resp: Optional[ProviderResponse] = None
        error_status: Optional[str] = None
        req_response_format = {"type": "json_object"} if routing.selected_agent == "deep_listening" else None

        try:
            provider_resp = await primary_provider.generate(
                messages=context_messages,
                system_prompt=system_prompt,
                agent_name=routing.selected_agent,  # type: ignore
                response_format=req_response_format,
            )
            fb_from = provider_resp.raw_metadata.get("fallback_from_model")
            if fb_from:
                routing.fallback_used = True
                routing.fallback_from_provider = routing.provider
                routing.fallback_from_model = str(fb_from)
                routing.model = provider_resp.model
                error_status = provider_resp.raw_metadata.get(
                    "primary_error", f"Primary {fb_from} failed; gateway fallback used"
                )
        except ProviderError as primary_err:
            error_status = f"Primary {routing.provider}:{routing.model} failed: {primary_err.message}"
            # Fallback to the other two agents' providers (all still Vercel AI Gateway)
            for fb_name in self.registry.fallback_order(routing.selected_agent):
                fb_provider = self.registry.get(fb_name)
                try:
                    provider_resp = await fb_provider.generate(
                        messages=context_messages,
                        system_prompt=system_prompt,
                        agent_name=routing.selected_agent,  # type: ignore
                        response_format=req_response_format,
                    )
                    routing.fallback_used = True
                    routing.fallback_from_provider = routing.provider
                    routing.fallback_from_model = routing.model
                    routing.provider = "vercel_ai_gateway"  # type: ignore
                    routing.model = provider_resp.model
                    break
                except ProviderError:
                    continue


        if provider_resp is None or not (provider_resp.text or "").strip():
            logger.warning("All live providers failed or returned empty text (%s). Falling back to labeled simulation mode.", error_status)
            error_status = error_status or "Provider returned empty response"
            routing.fallback_used = True
            routing.fallback_from_provider = routing.provider
            routing.fallback_from_model = routing.model
            provider_resp = simulate_provider_response(
                provider=routing.provider,
                model=routing.model,
                agent=routing.selected_agent,
                messages=context_messages,
                system_prompt=system_prompt,
            )
            provider_resp.simulation_mode = True

        # 7. Output Validation & Structured Extraction
        structured_extraction: Optional[Dict[str, Any]] = None
        response_text = provider_resp.text
        if routing.selected_agent == "deep_listening":
            response_text, structured_extraction = self._parse_deep_listening_output(response_text)
        response_text = validate_assistant_output(response_text)
        if not response_text.strip():
            response_text = (
                "Thank you for sharing what you're going through. I'm listening—could you tell me a bit more about what feels heaviest right now?"
            )

        # 8. Update Conversation Working State
        new_state = dict(conv.conversation_state or {})
        if routing.selected_agent == "guided_reflection":
            new_state["in_guided_exercise"] = True
            new_state["last_reflection_prompt"] = response_text[:200]
        else:
            new_state["in_guided_exercise"] = False
        if structured_extraction and structured_extraction.get("themes"):
            new_state["recent_themes"] = structured_extraction["themes"]

        conv.active_agent = routing.selected_agent
        conv.conversation_state = new_state

        total_ms = round((time.perf_counter() - req_start) * 1000, 2)

        # 9. Persist Assistant Message & Observability Logs
        assistant_msg = MessageORM(
            conversation_id=conv.id,
            user_id=user_id,
            role="assistant",
            content=response_text,
            selected_agent=routing.selected_agent,
            selected_provider=routing.provider,
            selected_model=provider_resp.model,
            routing_reason=routing.routing_reason,
            input_tokens=provider_resp.token_usage.input_tokens,
            output_tokens=provider_resp.token_usage.output_tokens,
            total_tokens=provider_resp.token_usage.total_tokens,
            latency_ms=provider_resp.latency_ms,
            memory_retrieved=memory_summary.memories_retrieved_count > 0,
            memory_included=memory_summary.memories_included_count > 0,
            fallback_used=routing.fallback_used,
        )
        db.add(assistant_msg)
        await db.flush()

        await self.memory_manager.log_retrieval(
            db=db,
            user_id=user_id,
            conversation_id=conv.id,
            message_id=assistant_msg.id,
            query=req.message,
            summary=memory_summary,
        )

        db.add(
            ModelExecutionLogORM(
                user_id=user_id,
                conversation_id=conv.id,
                message_id=assistant_msg.id,
                agent=routing.selected_agent,
                provider=routing.provider,
                model=provider_resp.model,
                routing_reason=routing.routing_reason,
                routing_confidence=routing.confidence,
                input_tokens=provider_resp.token_usage.input_tokens,
                output_tokens=provider_resp.token_usage.output_tokens,
                total_tokens=provider_resp.token_usage.total_tokens,
                latency_ms=provider_resp.latency_ms,
                memory_retrieval_latency_ms=memory_summary.retrieval_latency_ms,
                total_request_latency_ms=total_ms,
                fallback_used=routing.fallback_used,
                fallback_from_provider=routing.fallback_from_provider,
                fallback_from_model=routing.fallback_from_model,
                error_status=error_status,
                simulation_mode=provider_resp.simulation_mode,
            )
        )

        # 10. Extract Semantic & Episodic Memories asynchronously in same transaction
        await self.memory_manager.extract_and_store_memories(
            db=db,
            user_id=user_id,
            conversation=conv,
            user_message=user_msg,
            consent_to_memory=req.consent_to_memory,
            structured_extraction=structured_extraction,
        )

        # 11. Critical Situation Check -> Single Best Therapist Recommendation + Why-Log
        critical = assess_critical_situation(
            message=req.message,
            recent_user_messages=[m.content for m in working_msgs if m.role == "user"],
            extracted_themes=(structured_extraction or {}).get("themes") if structured_extraction else None,
            structured_extraction=structured_extraction,
            embedder=self.rec_engine.embedder,
        )
        # If the LLM itself recognized an emergency/self-harm risk on a subtle/misspelled phrasing,
        # normalize the reply to our single concise message + trigger therapist matching.
        if not critical.triggered and assistant_response_indicates_crisis(response_text):
            critical = assess_critical_situation("suicide", embedder=self.rec_engine.embedder)
            critical.trigger_reason = "LLM safety signal detected acute self-harm or crisis risk in conversation."
            critical.matched_signals = ["llm-detected crisis risk"]

        if critical.triggered and critical.severity_level == "crisis":
            response_text = CRISIS_RESPONSE_MESSAGE
            assistant_msg.content = response_text

        therapist_rec: Optional[ChatTherapistRecommendation] = None
        if critical.triggered and critical.severity_level is not None:
            therapist_rec = await self.rec_engine.recommend_one_for_chat(
                db=db,
                user_id=user_id,
                conversation_id=conv.id,
                message_id=assistant_msg.id,
                user_message=req.message,
                severity_level=critical.severity_level,
                trigger_reason=critical.trigger_reason,
                matched_signals=critical.matched_signals,
                focus_terms=critical.focus_terms,
                memory_snippets=[m.content for m in memory_summary.memories],
            )

        await db.commit()
        await db.refresh(assistant_msg)

        return ChatResponse(
            conversation_id=conv.id,
            message_id=assistant_msg.id,
            response=response_text,
            structured_extraction=structured_extraction,
            execution=ExecutionMetadata(
                agent=routing.selected_agent,
                provider=routing.provider,
                model=provider_resp.model,
                routing_decision=routing,
                token_usage=provider_resp.token_usage,
                model_latency_ms=provider_resp.latency_ms,
                memory_retrieval_latency_ms=memory_summary.retrieval_latency_ms,
                total_request_latency_ms=total_ms,
                fallback_used=routing.fallback_used,
                error_status=error_status,
                simulation_mode=provider_resp.simulation_mode,
                safety_triggered=False,
            ),
            memory_retrieval=memory_summary,
            therapist_recommendation=therapist_rec,
            conversation_state=new_state,
            created_at=assistant_msg.created_at,
        )
