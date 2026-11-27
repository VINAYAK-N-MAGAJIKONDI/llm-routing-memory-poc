import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.database.db import get_session_factory, init_db
from app.recommendations.engine import ensure_therapists_seeded


async def main():
    await init_db()
    factory = get_session_factory()
    async with factory() as db:
        count = await ensure_therapists_seeded(db)
        print(f"Seeded {count} fictional demo therapist profiles.")


if __name__ == "__main__":
    asyncio.run(main())
