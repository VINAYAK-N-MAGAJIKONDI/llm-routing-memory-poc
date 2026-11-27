import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.database.db import DEFAULT_DEMO_USER_ID, get_session_factory, init_db
from app.database.orm_models import (
    ConversationORM,
    EpisodicMemoryORM,
    SemanticMemoryORM,
    UserPreferenceORM,
)
from app.memory.embeddings import get_embedding_service
from app.recommendations.engine import ensure_therapists_seeded


async def main():
    await init_db()
    factory = get_session_factory()
    emb = get_embedding_service()
    async with factory() as db:
        await ensure_therapists_seeded(db, emb)

        conv1 = ConversationORM(
            user_id=DEFAULT_DEMO_USER_ID,
            title="Examination stress & family expectations",
            active_agent="deep_listening",
            summary_generated=True,
        )
        db.add(conv1)
        await db.flush()

        ep_summary = "User discussed examination anxiety and fear of disappointing family."
        db.add(
            EpisodicMemoryORM(
                user_id=DEFAULT_DEMO_USER_ID,
                conversation_id=conv1.id,
                summary=ep_summary,
                topics=["examinations", "family", "anxiety"],
                entities=[],
                embedding=emb.embed(ep_summary),
                consent_status="granted",
            )
        )

        for content, cat in [
            ("User is a university student.", "personal_context"),
            ("User prefers short, reflective questions instead of long explanations.", "communication_preference"),
            ("User has mentioned examination-related stress.", "recurring_stressor"),
        ]:
            db.add(
                SemanticMemoryORM(
                    user_id=DEFAULT_DEMO_USER_ID,
                    memory_content=content,
                    memory_category=cat,
                    source_type="explicit_user_statement",
                    source_conversation_id=conv1.id,
                    embedding=emb.embed(content),
                    confidence=0.95,
                    consent_status="granted",
                )
            )

        for key, val in [
            ("preferred_language", "English"),
            ("communication_style", "concise, one reflective question at a time"),
            ("session_modality", "online"),
            ("therapist_budget", 90),
        ]:
            db.add(
                UserPreferenceORM(
                    user_id=DEFAULT_DEMO_USER_ID,
                    preference_key=key,
                    preference_value=val,
                )
            )

        await db.commit()
        print("Seeded demo memories, preferences, and fictional therapists.")


if __name__ == "__main__":
    asyncio.run(main())
