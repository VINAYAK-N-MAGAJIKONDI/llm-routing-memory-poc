import hashlib
import math
import os
from typing import List
import numpy as np

from app.core.config import get_settings


class EmbeddingService:
    def __init__(self):
        settings = get_settings()
        self.provider_name = settings.embedding_provider
        self.model_name = settings.embedding_model
        self.dim = settings.embedding_dim
        self._fastembed_model = None
        self._load_attempted = False

    def _ensure_fastembed(self):
        if self._load_attempted:
            return self._fastembed_model
        self._load_attempted = True
        if self.provider_name != "fastembed":
            return None
        try:
            from fastembed import TextEmbedding
            cache_dir = os.environ.get("FASTEMBED_CACHE_PATH")
            if not cache_dir and os.environ.get("VERCEL"):
                cache_dir = "/tmp/fastembed_cache"
            self._fastembed_model = (
                TextEmbedding(model_name=self.model_name, cache_dir=cache_dir)
                if cache_dir
                else TextEmbedding(model_name=self.model_name)
            )
        except Exception:
            self._fastembed_model = None
        return self._fastembed_model

    def _hash_embed(self, text: str) -> List[float]:
        """Deterministic lightweight 384-d n-gram projection fallback."""
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split()
        if not tokens:
            return vec.tolist()
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] % 2 == 0) else -1.0
            vec[idx] += sign
            # Also add bigram/character trigram signal for partial semantic overlap
            for i in range(max(0, len(tok) - 2)):
                tri = tok[i : i + 3]
                ht = hashlib.md5(tri.encode("utf-8")).digest()
                tidx = int.from_bytes(ht[:4], "little") % self.dim
                tsign = 1.0 if (ht[4] % 2 == 0) else -1.0
                vec[tidx] += 0.35 * tsign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return [round(float(x), 6) for x in vec]

    def embed(self, text: str) -> List[float]:
        model = self._ensure_fastembed()
        if model is not None:
            try:
                emb = next(model.embed([text]))
                return [round(float(x), 6) for x in emb]
            except Exception:
                pass
        return self._hash_embed(text)

    @staticmethod
    def cosine_similarity(a: List[float] | None, b: List[float] | None) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        va = np.array(a, dtype=np.float32)
        vb = np.array(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom == 0.0 or math.isnan(denom):
            return 0.0
        sim = float(np.dot(va, vb) / denom)
        return max(0.0, min(1.0, sim))


_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
