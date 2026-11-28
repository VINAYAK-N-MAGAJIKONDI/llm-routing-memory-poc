import asyncio
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app.api.routes import router as api_v1_router
from app.core.config import get_settings
from app.database.db import get_session_factory, init_db
from app.recommendations.engine import ensure_therapists_seeded

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mindcare")


_db_initialized = False
_init_lock = asyncio.Lock()


async def ensure_initialized() -> None:
    global _db_initialized
    if _db_initialized:
        return
    async with _init_lock:
        if _db_initialized:
            return
        # Fast path: check if DB already has therapists and users created (skips 2-3s of slow DDL on serverless cold starts)
        try:
            from sqlalchemy import text
            factory = get_session_factory()
            async with factory() as db:
                res = await db.execute(text("SELECT 1 FROM therapists LIMIT 1"))
                if res.scalar_one_or_none() is not None:
                    _db_initialized = True
                    return
        except Exception:
            pass  # Fall back to full init_db if tables aren't created yet

        await init_db()
        factory = get_session_factory()
        async with factory() as db:
            seeded = await ensure_therapists_seeded(db)
            if seeded:
                logger.info("Seeded %d fictional demo therapist profiles.", seeded)
        _db_initialized = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    await ensure_initialized()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    limiter = Limiter(key_func=get_remote_address, default_limits=["120/minute"])

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Three-Model Routing, Multi-Layer Memory & Critical Support Matching POC",
        lifespan=lifespan,
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)

    origins = [o.rstrip("/") for o in settings.cors_origins] or ["http://localhost:3000"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=r"^https://.*\.vercel\.app$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def lazy_init_middleware(request: Request, call_next):
        await ensure_initialized()
        return await call_next(request)

    @app.get("/")
    async def root():
        return {"status": "ok", "service": settings.app_name, "health": f"{settings.api_v1_prefix}/health"}

    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
