"""
VercelAIGatewayProvider
=======================
Single, shared HTTP client that talks to the Vercel AI Gateway
OpenAI-compatible endpoint (https://ai-gateway.vercel.sh/v1).

All three MindCare specialist agents (Lightweight, Deep Listening,
Guided Reflection) use separate instances of this class, each
configured with its own model ID via environment variables:

  LIGHTWEIGHT_MODEL_ID
  DEEP_LISTENING_MODEL_ID
  GUIDED_REFLECTION_MODEL_ID

No provider-specific SDK is imported here.  Every API call goes
through the gateway, so the application never contacts Gemini,
Groq, OpenAI, or Anthropic directly.
"""

import time
from typing import Any, Dict, List, Optional

import httpx

from app.providers.base import BaseModelProvider, ProviderError, ProviderResponse
from app.providers.simulator import simulate_provider_response
from app.schemas.models import TokenUsage


GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"
CHAT_COMPLETIONS_PATH = "/chat/completions"


class VercelAIGatewayProvider(BaseModelProvider):
    """
    OpenAI-compatible client targeting the Vercel AI Gateway.

    Parameters
    ----------
    agent_name        : one of "lightweight_conversation" | "deep_listening" |
                        "guided_reflection"
    model_id          : the per-agent model ID, e.g. "recursive/flint-v1.0"
    fallback_model_id : model to try if primary fails (also via gateway)
    api_key           : AI_GATEWAY_API_KEY (server-side, never sent to frontend)
    base_url          : override for self-hosted or staged gateway instances
    """

    provider_name = "vercel_ai_gateway"

    def __init__(
        self,
        agent_name: str,
        model_id: str,
        api_key: str,
        fallback_model_id: Optional[str] = None,
        base_url: str = GATEWAY_BASE_URL,
        timeout: float = 30.0,
        max_retries: int = 2,
        simulation_mode: bool = False,
    ):
        super().__init__(
            model_id=model_id,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.agent_name = agent_name
        self.fallback_model_id = fallback_model_id
        self.base_url = base_url.rstrip("/")
        self.simulation_mode = simulation_mode
        self._endpoint = f"{self.base_url}{CHAT_COMPLETIONS_PATH}"

    # ------------------------------------------------------------------
    # Core generate method
    # ------------------------------------------------------------------

    async def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        temperature: float = 0.6,
        max_tokens: int = 1800,
        agent_name: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        effective_agent = agent_name or self.agent_name

        if self.simulation_mode or not self.api_key.strip():
            resp = simulate_provider_response(
                provider=self.provider_name,
                model=self.model_id,
                agent=effective_agent,
                messages=messages,
                system_prompt=system_prompt,
            )
            self._last_usage = resp.token_usage
            return resp

        try:
            return await self._call_gateway(
                model=self.model_id,
                messages=messages,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except ProviderError as primary_err:
            # Gateway-level fallback: same gateway, different model
            if self.fallback_model_id and self.fallback_model_id != self.model_id:
                try:
                    fallback_resp = await self._call_gateway(
                        model=self.fallback_model_id,
                        messages=messages,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                    )
                    fallback_resp.raw_metadata["fallback_from_model"] = self.model_id
                    fallback_resp.raw_metadata["primary_error"] = primary_err.message
                    return fallback_resp
                except ProviderError:
                    pass
            raise primary_err

    # ------------------------------------------------------------------
    # Internal HTTP call
    # ------------------------------------------------------------------

    async def _call_gateway(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> ProviderResponse:
        """POST /v1/chat/completions to the Vercel AI Gateway."""
        chat_messages: List[Dict[str, str]] = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        chat_messages.extend(messages)

        # Disable hidden chain-of-thought reasoning tokens on reasoning models (e.g., Nemotron)
        # so they emit direct content instead of exhausting max_tokens inside message.reasoning.
        include_reasoning_flag = True
        current_response_format = response_format
        current_max_tokens = max_tokens
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Agent-Role": self.agent_name,
        }

        last_err: Optional[ProviderError] = None
        for attempt in range(self.max_retries + 1):
            payload: Dict[str, Any] = {
                "model": model,
                "messages": chat_messages,
                "temperature": temperature,
                "max_tokens": current_max_tokens,
            }
            if include_reasoning_flag:
                payload["reasoning"] = {"enabled": False}
            if current_response_format:
                payload["response_format"] = current_response_format

            start = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    r = await client.post(self._endpoint, json=payload, headers=headers)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)

                if r.status_code >= 400:
                    err_body = r.text[:400]
                    # If model rejects response_format, strip it and retry immediately
                    if r.status_code == 400 and current_response_format and "response_format" in err_body.lower():
                        current_response_format = None
                        continue
                    # If a future model rejects the `reasoning` parameter, strip it and retry immediately
                    if r.status_code == 400 and include_reasoning_flag and "reasoning" in err_body.lower():
                        include_reasoning_flag = False
                        continue
                    raise ProviderError(
                        self.provider_name,
                        model,
                        f"HTTP {r.status_code}: {err_body}",
                        status_code=r.status_code,
                    )

                data: Dict[str, Any] = r.json()
                choices = data.get("choices") or []
                if not choices:
                    raise ProviderError(
                        self.provider_name, model, "Empty choices list in gateway response"
                    )

                choice0 = choices[0]
                msg_obj = choice0.get("message") or {}
                text = (msg_obj.get("content") or "").strip()
                finish_reason = choice0.get("finish_reason")

                usage = data.get("usage") or {}
                in_tok: Optional[int] = usage.get("prompt_tokens")
                out_tok: Optional[int] = usage.get("completion_tokens")
                tot_tok: Optional[int] = usage.get("total_tokens")
                if tot_tok is None and in_tok is not None and out_tok is not None:
                    tot_tok = in_tok + out_tok

                # Reject empty assistant output so callers retry or fall back instead of showing blank messages
                if not text:
                    had_reasoning = bool(msg_obj.get("reasoning") or msg_obj.get("reasoning_content"))
                    if attempt < self.max_retries and finish_reason == "length":
                        current_max_tokens = min(4000, current_max_tokens * 2)
                        raise ProviderError(
                            self.provider_name,
                            model,
                            f"Empty assistant content (finish_reason=length, reasoning={had_reasoning}, out_tokens={out_tok})",
                        )
                    raise ProviderError(
                        self.provider_name,
                        model,
                        f"Gateway returned empty assistant content (finish_reason={finish_reason}, reasoning={had_reasoning}, out_tokens={out_tok})",
                    )

                usage_available = any(v is not None for v in (in_tok, out_tok, tot_tok))
                token_usage = TokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    usage_available=usage_available,
                    usage_source="provider_api" if usage_available else "unavailable",
                )
                self._last_usage = token_usage

                actual_model = data.get("model") or model

                return ProviderResponse(
                    text=text,
                    provider=self.provider_name,
                    model=actual_model,
                    token_usage=token_usage,
                    latency_ms=latency_ms,
                    raw_metadata={
                        "gateway_id": data.get("id"),
                        "finish_reason": finish_reason,
                        "gateway_model": actual_model,
                    },
                    simulation_mode=False,
                )

            except ProviderError as exc:
                last_err = exc
                if exc.status_code and 400 <= exc.status_code < 500 and exc.status_code != 429:
                    raise
            except Exception as exc:
                last_err = ProviderError(self.provider_name, model, str(exc))

        assert last_err is not None
        raise last_err

    # ------------------------------------------------------------------
    # Metadata / health
    # ------------------------------------------------------------------

    def get_model_metadata(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "agent": self.agent_name,
            "model": self.model_id,
            "fallback_model": self.fallback_model_id,
            "gateway_url": self.base_url,
            "configured": bool(self.api_key.strip()),
            "simulation_mode": self.simulation_mode,
        }

    async def health_check(self) -> Dict[str, Any]:
        if self.simulation_mode or not self.api_key.strip():
            return {
                "provider": self.provider_name,
                "agent": self.agent_name,
                "model": self.model_id,
                "status": "simulation_mode",
            }
        probe_url = f"{self.base_url}/models"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(
                    probe_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
            return {
                "provider": self.provider_name,
                "agent": self.agent_name,
                "model": self.model_id,
                "status": "ok" if r.status_code < 400 else f"error_{r.status_code}",
                "gateway_url": self.base_url,
            }
        except Exception as exc:
            return {
                "provider": self.provider_name,
                "agent": self.agent_name,
                "model": self.model_id,
                "status": "unreachable",
                "detail": str(exc),
            }
