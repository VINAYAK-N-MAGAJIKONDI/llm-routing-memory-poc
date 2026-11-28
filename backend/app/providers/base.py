from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.schemas.models import TokenUsage


@dataclass
class ProviderResponse:
    text: str
    provider: str
    model: str
    token_usage: TokenUsage
    latency_ms: float
    raw_metadata: Dict[str, Any] = field(default_factory=dict)
    simulation_mode: bool = False
    error: Optional[str] = None


class ProviderError(Exception):
    def __init__(self, provider: str, model: str, message: str, status_code: Optional[int] = None):
        self.provider = provider
        self.model = model
        self.message = message
        self.status_code = status_code
        super().__init__(f"[{provider}:{model}] {message}")


class BaseModelProvider(ABC):
    provider_name: str

    def __init__(self, model_id: str, api_key: str, timeout: float = 30.0, max_retries: int = 2):
        self.model_id = model_id
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_usage: Optional[TokenUsage] = None

    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        temperature: float = 0.6,
        max_tokens: int = 800,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        ...

    def get_usage(self) -> Optional[TokenUsage]:
        return self._last_usage

    def get_model_metadata(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_id,
            "configured": bool(self.api_key.strip()),
        }

    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        ...
