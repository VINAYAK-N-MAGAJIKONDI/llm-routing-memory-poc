import pytest
from httpx import ASGITransport, AsyncClient

from app.providers.base import ProviderError, ProviderResponse
from app.schemas.models import TokenUsage


@pytest.mark.asyncio
async def test_observability_and_fallback_logging(app, monkeypatch):
    transport = ASGITransport(app=app)
    uid = "obs-user-001"

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Normal call -> verify provider, model, tokens, latency
        r1 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": uid},
            json={"message": "Hello"},
        )
        assert r1.status_code == 200
        exec1 = r1.json()["execution"]
        # All agents now go through the Vercel AI Gateway
        assert exec1["provider"] == "vercel_ai_gateway"
        assert exec1["model"]
        assert exec1["token_usage"]["usage_available"] is True
        assert exec1["total_request_latency_ms"] >= 0

        # 2. Simulate primary provider failure -> fallback recorded explicitly
        from app.api.routes import orchestrator

        lightweight_provider = orchestrator.registry.get("lightweight_conversation")

        async def fail_primary(*args, **kwargs):
            raise ProviderError(
                "vercel_ai_gateway",
                lightweight_provider.model_id,
                "Simulated 429 quota error",
                429,
            )

        monkeypatch.setattr(lightweight_provider, "generate", fail_primary)

        r2 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": uid},
            json={"message": "Good morning"},
        )
        assert r2.status_code == 200
        exec2 = r2.json()["execution"]
        assert exec2["fallback_used"] is True
        assert exec2["routing_decision"]["fallback_from_provider"] == "vercel_ai_gateway"
        assert exec2["provider"] == "vercel_ai_gateway"
        assert exec2["error_status"] and "Simulated 429" in exec2["error_status"]

        # 3. Missing token info from provider -> marked unavailable, never fabricated
        monkeypatch.undo()

        async def no_usage_response(*args, **kwargs):
            return ProviderResponse(
                text="Hello without usage metadata.",
                provider="vercel_ai_gateway",
                model=lightweight_provider.model_id,
                token_usage=TokenUsage(
                    input_tokens=None,
                    output_tokens=None,
                    total_tokens=None,
                    usage_available=False,
                    usage_source="unavailable",
                ),
                latency_ms=12.5,
                simulation_mode=False,
            )

        monkeypatch.setattr(
            orchestrator.registry.get("lightweight_conversation"),
            "generate",
            no_usage_response,
        )
        r3 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": uid},
            json={"message": "Hi"},
        )
        assert r3.status_code == 200
        tok3 = r3.json()["execution"]["token_usage"]
        assert tok3["usage_available"] is False
        assert tok3["usage_source"] == "unavailable"
        assert tok3["total_tokens"] is None

        # 4. Summary & logs endpoints reflect all calls
        logs_res = await client.get("/api/v1/model-logs", headers={"X-User-Id": uid})
        assert logs_res.status_code == 200
        assert len(logs_res.json()) >= 3
        assert any(l["fallback_used"] for l in logs_res.json())

        sum_res = await client.get("/api/v1/observability/summary", headers={"X-User-Id": uid})
        assert sum_res.status_code == 200
        summary = sum_res.json()
        assert summary["total_calls"] >= 3
        assert summary["fallback_frequency"] > 0

        # 5. Empty gateway content (e.g. reasoning model exhausted max_tokens) triggers fallback, never empty bubble
        import httpx
        from app.providers.vercel_ai_gateway_provider import VercelAIGatewayProvider

        gw = VercelAIGatewayProvider(
            agent_name="deep_listening",
            model_id="nvidia/nemotron-3.5-lightning-free",
            fallback_model_id="recursive/flint-v1.0",
            api_key="test-key",
            max_retries=0,
            simulation_mode=False,
        )

        async def mock_post(self_client, url, **kwargs):
            req_model = kwargs["json"]["model"]
            if req_model == "nvidia/nemotron-3.5-lightning-free":
                return httpx.Response(
                    200,
                    json={
                        "model": req_model,
                        "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "", "reasoning": "lots of thinking..."}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 900, "total_tokens": 950},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": req_model,
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Fallback real response."}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                },
            )

        monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)
        gw_resp = await gw.generate(messages=[{"role": "user", "content": "hello"}], system_prompt="sys")
        assert gw_resp.text == "Fallback real response."
        assert gw_resp.model == "recursive/flint-v1.0"
        assert gw_resp.raw_metadata["fallback_from_model"] == "nvidia/nemotron-3.5-lightning-free"
