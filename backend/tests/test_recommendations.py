import pytest
from app.database.orm_models import TherapistORM
from app.recommendations.engine import TherapistRecommendationEngine, ensure_therapists_seeded
from app.schemas.models import TherapistMatchRequest


@pytest.mark.asyncio
async def test_recommendation_filtering_and_ranking(db_session):
    await ensure_therapists_seeded(db_session)
    engine = TherapistRecommendationEngine()

    req = TherapistMatchRequest(
        concerns="I am dealing with exam anxiety, academic stress, and perfectionism.",
        preferred_language="English",
        max_budget=90.0,
        preferred_modality="online",
        preferred_approach="CBT",
    )
    resp = await engine.recommend(db=db_session, req=req, user_id="00000000-0000-0000-0000-000000000001")
    assert resp.total_candidates_evaluated >= 30
    assert len(resp.recommendations) == 5
    assert "FICTIONAL DEMONSTRATION DATA" in resp.disclaimer

    # Budget & modality hard filter verification
    for rec in resp.recommendations:
        assert rec.therapist.fee <= 90.0
        assert "online" in rec.therapist.modalities
        assert "English" in rec.therapist.languages
        assert rec.explanation

    # Stable ranking verification (descending score)
    scores = [r.compatibility_score for r in resp.recommendations]
    assert scores == sorted(scores, reverse=True)

    # Run twice -> deterministic identical order
    resp2 = await engine.recommend(db=db_session, req=req, user_id="00000000-0000-0000-0000-000000000001")
    assert [r.therapist.id for r in resp.recommendations] == [r.therapist.id for r in resp2.recommendations]


def test_hard_filters_invalid_credentials_and_empty_candidates():
    engine = TherapistRecommendationEngine()
    bad_therapist = TherapistORM(
        id="bad-1",
        name="Unqualified Person",
        credentials="Life Coach Certificate",
        verification_status="fictional_demo_unverified",
        experience_years=2,
        languages=["English"],
        expertise=["stress"],
        approaches=["Coaching"],
        modalities=["online"],
        fee=40.0,
        availability="Anytime",
        location="Remote",
        profile_description="General coaching",
        professional_experience="2 years",
        client_feedback_score=None,
        client_feedback_count=0,
    )
    req = TherapistMatchRequest(concerns="exam anxiety", max_budget=100.0)
    eligible, reasons = engine.filter_candidates([bad_therapist], req)
    assert eligible == []
    assert reasons.get("invalid_credentials") == 1


@pytest.mark.asyncio
async def test_missing_feedback_data_handled_gracefully(db_session):
    engine = TherapistRecommendationEngine()
    t = TherapistORM(
        id="missing-fb-1",
        name="Dr. No Feedback (Demo)",
        credentials="Ph.D., Clinical Psychology (Demo)",
        verification_status="fictional_demo_unverified",
        experience_years=5,
        languages=["English"],
        expertise=["exam anxiety"],
        approaches=["CBT"],
        modalities=["online"],
        fee=70.0,
        availability="Weekdays",
        location="Remote",
        profile_description="Helps with exam anxiety.",
        professional_experience="5 years",
        client_feedback_score=None,
        client_feedback_count=0,
    )
    req = TherapistMatchRequest(concerns="exam anxiety")
    vec = engine.embedder.embed(req.concerns)
    rec = engine.score_candidate(t, req, vec)
    assert 0.0 <= rec.compatibility_score <= 1.0
    assert any("feedback" in g.lower() for g in rec.mismatches_or_gaps)


@pytest.mark.asyncio
async def test_critical_chat_recommends_single_therapist_with_log(app):
    from httpx import ASGITransport, AsyncClient

    transport = ASGITransport(app=app)
    uid = "crit-rec-user-001"

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Normal greeting should NOT trigger therapist recommendation
        r_normal = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": uid},
            json={"message": "Hi Luna"},
        )
        assert r_normal.status_code == 200
        assert r_normal.json()["therapist_recommendation"] is None

        # 2. High distress / panic attack critical situation -> ONLY 1 therapist + explanation log
        r_panic = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": uid},
            json={
                "conversation_id": r_normal.json()["conversation_id"],
                "message": "I am having severe panic attacks, I can't breathe and I feel completely hopeless.",
            },
        )
        assert r_panic.status_code == 200
        data = r_panic.json()
        rec_bundle = data["therapist_recommendation"]
        assert rec_bundle is not None
        assert rec_bundle["recommendation"]["rank"] == 1
        assert rec_bundle["recommendation"]["therapist"]["name"]
        assert rec_bundle["log"]["triggered"] is True
        assert rec_bundle["log"]["severity_level"] == "high_distress"
        assert len(rec_bundle["log"]["matched_signals"]) >= 1
        assert rec_bundle["log"]["selection_rationale"]
        assert rec_bundle["log"]["candidates_evaluated"] >= 30

        # 3. Crisis safety message -> safety response + 1 recommended therapist + memory log synced
        r_crisis = await client.post(
            "/api/v1/chat",
            headers={"X-User-Id": uid},
            json={"message": "I want to kill myself"},
        )
        assert r_crisis.status_code == 200
        c_data = r_crisis.json()
        assert c_data["execution"]["safety_triggered"] is True
        assert c_data["therapist_recommendation"] is not None
        assert c_data["therapist_recommendation"]["log"]["severity_level"] == "crisis"
        assert c_data["therapist_recommendation"]["recommendation"]["rank"] == 1

        # 4. Reload conversation history -> recommendation & log preserved
        conv_res = await client.get(
            f"/api/v1/conversations/{r_normal.json()['conversation_id']}",
            headers={"X-User-Id": uid},
        )
        assert conv_res.status_code == 200
        msgs = conv_res.json()["messages"]
        assert any(m.get("therapist_recommendation") is not None for m in msgs)

        # 5. Recommendation logs endpoint exposes full audit trail
        rec_logs = await client.get("/api/v1/recommendation-logs", headers={"X-User-Id": uid})
        assert rec_logs.status_code == 200
        assert len(rec_logs.json()) >= 2

        # 6. Severe phrasing & typos ("super depressed", "harmful things", "sucide") trigger recommendation
        for msg_text, expected_sev in [
            ("iam super depressed and mentally stressed out", "high_distress"),
            ("iam planning to do super harmful things", "crisis"),
            ("iam planning sucide", "crisis"),
        ]:
            r_phr = await client.post(
                "/api/v1/chat",
                headers={"X-User-Id": uid},
                json={"message": msg_text},
            )
            assert r_phr.status_code == 200
            d_phr = r_phr.json()
            assert d_phr["therapist_recommendation"] is not None, f"Expected recommendation for: {msg_text}"
            assert d_phr["therapist_recommendation"]["log"]["severity_level"] == expected_sev
            assert d_phr["therapist_recommendation"]["recommendation"]["rank"] == 1
            assert "911" not in d_phr["response"] and "988" not in d_phr["response"]
