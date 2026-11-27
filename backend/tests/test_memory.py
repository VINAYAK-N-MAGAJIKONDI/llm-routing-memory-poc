import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.database.orm_models import EpisodicMemoryORM, MemoryRetrievalLogORM, SemanticMemoryORM
from app.memory.manager import MemoryManager


@pytest.mark.asyncio
async def test_memory_lifecycle_and_isolation(app, db_session):
    transport = ASGITransport(app=app)
    user_a = "user-a-test-001"
    user_b = "user-b-test-002"

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. New conversation stores messages & extracts semantic memory
        r1 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": user_a},
            json={"message": "I am a university student and I have been struggling with exams and prefer short questions."},
        )
        assert r1.status_code == 200
        conv_id = r1.json()["conversation_id"]

        # Verify semantic memories were stored
        mem_res = await client.get("/api/v1/memories", headers={"X-User-Id": user_a})
        assert mem_res.status_code == 200
        sem_list = mem_res.json()["semantic"]
        assert len(sem_list) >= 1

        # 2. Build episodic summary for conversation 1
        sum_res = await client.post(
            f"/api/v1/conversations/{conv_id}/summarize",
            headers={"X-User-Id": user_a},
        )
        assert sum_res.status_code == 200
        ep_id = sum_res.json()["id"]

        # 3. Greeting in new conversation must NOT retrieve historical memory
        r2 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": user_a},
            json={"message": "Hi Luna"},
        )
        assert r2.status_code == 200
        assert r2.json()["memory_retrieval"]["retrieval_needed"] is False
        assert r2.json()["memory_retrieval"]["memories_retrieved_count"] == 0

        # 4. Asking about previous exams in a new conversation MUST retrieve episodic/semantic memory
        conv2_id = r2.json()["conversation_id"]
        r3 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": user_a},
            json={
                "conversation_id": conv2_id,
                "message": "Do you remember what I told you about my exams?",
            },
        )
        assert r3.status_code == 200
        ret = r3.json()["memory_retrieval"]
        assert ret["retrieval_needed"] is True
        assert ret["memories_retrieved_count"] >= 1
        retrieved_ids = [m["memory_id"] for m in ret["memories"]]

        # 5. Memory retrieval logs contain source IDs
        logs_res = await client.get("/api/v1/memory-logs", headers={"X-User-Id": user_a})
        assert logs_res.status_code == 200
        assert any(l["retrieved_memory_ids"] for l in logs_res.json())

        # 6. User B cannot access User A's memories or conversations
        b_mems = await client.get("/api/v1/memories", headers={"X-User-Id": user_b})
        assert b_mems.status_code == 200
        assert len(b_mems.json()["semantic"]) == 0
        assert len(b_mems.json()["episodic"]) == 0

        b_conv = await client.get(f"/api/v1/conversations/{conv_id}", headers={"X-User-Id": user_b})
        assert b_conv.status_code == 404

        # 7. Deleting a memory prevents future retrieval
        for mid in retrieved_ids:
            del_res = await client.delete(f"/api/v1/memories/{mid}", headers={"X-User-Id": user_a})
            assert del_res.status_code == 200

        r4 = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": user_a},
            json={
                "conversation_id": conv2_id,
                "message": "Do you remember what I told you about my exams?",
            },
        )
        assert r4.status_code == 200
        for m in r4.json()["memory_retrieval"]["memories"]:
            assert m["memory_id"] not in retrieved_ids

        # 8. Explicit preferences stored separately
        pref_res = await client.put(
            "/api/v1/preferences",
            headers={"X-User-Id": user_a},
            json={"preferences": {"preferred_language": "English", "therapist_budget": 90}},
        )
        assert pref_res.status_code == 200
        mems_after = await client.get("/api/v1/memories", headers={"X-User-Id": user_a})
        assert len(mems_after.json()["preferences"]) == 2

        # 9. Relationship/life-event memory extraction & enriched memory log details
        r_breakup = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": user_a},
            json={"message": "I broke up with my ex recently and feel stuck."},
        )
        assert r_breakup.status_code == 200
        r_recall = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": user_a},
            json={"message": "Do you know what happened with my ex?"},
        )
        assert r_recall.status_code == 200
        assert r_recall.json()["memory_retrieval"]["retrieval_needed"] is True
        assert r_recall.json()["memory_retrieval"]["memories_retrieved_count"] >= 1

        # Enriched memory-logs endpoint resolves retrieved_memories_detail
        logs_res2 = await client.get("/api/v1/memory-logs", headers={"X-User-Id": user_a})
        assert logs_res2.status_code == 200
        assert any(l.get("retrieved_memories_detail") for l in logs_res2.json())

        # last_accessed_at updated on semantic memories after retrieval
        mems_final = await client.get("/api/v1/memories", headers={"X-User-Id": user_a})
        assert any(s.get("last_accessed_at") is not None for s in mems_final.json()["semantic"])
