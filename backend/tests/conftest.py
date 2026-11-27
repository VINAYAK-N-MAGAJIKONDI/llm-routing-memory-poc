import os
import sys
from pathlib import Path
import pytest
import pytest_asyncio

# Ensure backend/ is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Use isolated fast test DB and hash embeddings for fast deterministic unit/integration tests
os.environ["SIMULATION_MODE"] = "true"
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["SUPABASE_DATABASE_URL"] = ""
os.environ["LOCAL_SQLITE_PATH"] = str(BACKEND_DIR / "test_mindcare.db")

from app.core.config import get_settings
from app.database.db import get_session_factory, init_db, reset_engine
from app.main import create_app


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_test_db():
    get_settings.cache_clear()
    reset_engine()
    db_file = BACKEND_DIR / "test_mindcare.db"
    if db_file.exists():
        db_file.unlink()
    await init_db()
    yield
    reset_engine()
    if db_file.exists():
        try:
            db_file.unlink()
        except Exception:
            pass


@pytest.fixture
def app():
    return create_app()


@pytest_asyncio.fixture
async def db_session():
    factory = get_session_factory()
    async with factory() as session:
        yield session
