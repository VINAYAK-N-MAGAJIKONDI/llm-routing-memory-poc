from typing import Dict
from app.core.config import Settings, get_settings
from app.providers.base import BaseModelProvider
from app.providers.vercel_ai_gateway_provider import VercelAIGatewayProvider


class ProviderRegistry:
    """
    Instantiates one VercelAIGatewayProvider per specialist agent.
    All three route through the same Vercel AI Gateway API key but
    carry independent, configurable model IDs.
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        sim = self.settings.is_simulation()

        self.providers: Dict[str, BaseModelProvider] = {
            "lightweight": VercelAIGatewayProvider(
                agent_name="lightweight_conversation",
                model_id=self.settings.lightweight_model_id,
                fallback_model_id=self.settings.lightweight_fallback_model_id,
                api_key=self.settings.ai_gateway_api_key,
                base_url=self.settings.ai_gateway_base_url,
                timeout=self.settings.provider_timeout_seconds,
                max_retries=self.settings.provider_max_retries,
                simulation_mode=sim,
            ),
            "deep_listening": VercelAIGatewayProvider(
                agent_name="deep_listening",
                model_id=self.settings.deep_listening_model_id,
                fallback_model_id=self.settings.deep_listening_fallback_model_id,
                api_key=self.settings.ai_gateway_api_key,
                base_url=self.settings.ai_gateway_base_url,
                timeout=self.settings.provider_timeout_seconds,
                max_retries=self.settings.provider_max_retries,
                simulation_mode=sim,
            ),
            "guided_reflection": VercelAIGatewayProvider(
                agent_name="guided_reflection",
                model_id=self.settings.guided_reflection_model_id,
                fallback_model_id=self.settings.guided_reflection_fallback_model_id,
                api_key=self.settings.ai_gateway_api_key,
                base_url=self.settings.ai_gateway_base_url,
                timeout=self.settings.provider_timeout_seconds,
                max_retries=self.settings.provider_max_retries,
                simulation_mode=sim,
            ),
        }

    # Map agent name -> provider key
    _AGENT_PROVIDER: Dict[str, str] = {
        "lightweight_conversation": "lightweight",
        "deep_listening": "deep_listening",
        "guided_reflection": "guided_reflection",
    }

    def get(self, provider_name: str) -> BaseModelProvider:
        """
        Accepts either the agent name (e.g. "lightweight_conversation")
        or the internal provider key (e.g. "lightweight").
        """
        key = self._AGENT_PROVIDER.get(provider_name, provider_name)
        if key not in self.providers:
            raise ValueError(f"Unknown provider/agent: {provider_name!r}")
        return self.providers[key]

    def fallback_order(self, primary: str) -> list[str]:
        """Return the other two provider keys as fallback candidates."""
        all_keys = list(self.providers.keys())
        primary_key = self._AGENT_PROVIDER.get(primary, primary)
        return [k for k in all_keys if k != primary_key]

    def metadata(self) -> list[dict]:
        return [p.get_model_metadata() for p in self.providers.values()]
