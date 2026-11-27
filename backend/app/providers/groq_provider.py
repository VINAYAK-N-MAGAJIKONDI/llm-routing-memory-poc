import time
from typing import Any, Dict, List
import httpx

from app.providers.base import BaseModelProvider, ProviderError, ProviderResponse
from app.providers.simulator import simulate_provider_response
from app.schemas.models import TokenUsage


class GroqProvider(BaseModelProvider):
    provider_name = "groq"
    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        model_id: str,
        api_key: str,
        timeout: float = 30.0,
        max_retries: int = 2,
        simulation_mode: bool = False,
    ):
        super().__init__(model_id=model_id, api_key=api_key, timeout=timeout, max_retries=max_retries)
        self.simulation_mode = simulation_mode

    async def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        temperature: float = 0.6,
        max_tokens: int = 1000,
        agent_name: str = "deep_listening",
    ) -> ProviderResponse:
        if self.simulation_mode or not self.api_key.strip():
            resp = simulate_provider_response(
                provider=self.provider_name,
                model=self.model_id,
                agent=agent_name,
                messages=messages,
                system_prompt=system_prompt,
            )
            self._last_usage = resp.token_usage
            return resp

        chat_messages = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        for m in messages:
            chat_messages.append({"role": m["role"], "content": m["content"]})

        payload = {
            "model": self.model_id,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    r = await client.post(self.API_URL, json=payload, headers=headers)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)

                if r.status_code >= 400:
                    raise ProviderError(
                        self.provider_name,
                        self.model_id,
                        f"HTTP {r.status_code}: {r.text[:300]}",
                        status_code=r.status_code,
                    )

                data = r.json()
                choices = data.get("choices", [])
                if not choices:
                    raise ProviderError(self.provider_name, self.model_id, "Empty choices in Groq response")

                text = (choices[0].get("message", {}).get("content") or "").strip()
                usage = data.get("usage") or {}
                in_tok = usage.get("prompt_tokens")
                out_tok = usage.get("completion_tokens")
                tot_tok = usage.get("total_tokens")
                if tot_tok is None and in_tok is not None and out_tok is not None:
                    tot_tok = in_tok + out_tok

                usage_available = in_tok is not None or out_tok is not None or tot_tok is not None
                token_usage = TokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    usage_available=usage_available,
                    usage_source="provider_api" if usage_available else "unavailable",
                )
                self._last_usage = token_usage
                return ProviderResponse(
                    text=text,
                    provider=self.provider_name,
                    model=data.get("model", self.model_id),
                    token_usage=token_usage,
                    latency_ms=latency_ms,
                    raw_metadata={"id": data.get("id")},
                    simulation_mode=False,
                )
            except ProviderError as exc:
                last_err = exc
                if exc.status_code and 400 <= exc.status_code < 500 and exc.status_code != 429:
                    raise
            except Exception as exc:
                last_err = ProviderError(self.provider_name, self.model_id, str(exc))

        assert last_err is not None
        raise last_err

    async def health_check(self) -> Dict[str, Any]:
        if self.simulation_mode or not self.api_key.strip():
            return {"provider": self.provider_name, "model": self.model_id, "status": "simulation_mode"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
            return {
                "provider": self.provider_name,
                "model": self.model_id,
                "status": "ok" if r.status_code == 200 else f"error_{r.status_code}",
            }
        except Exception as exc:
            return {"provider": self.provider_name, "model": self.model_id, "status": "unreachable", "detail": str(exc)}
