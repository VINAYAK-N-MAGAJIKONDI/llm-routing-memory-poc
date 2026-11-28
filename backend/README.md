# Backend Architecture & Service Guide

FastAPI serverless backend service powering the multi-agent LLM routing, four-tier persistent memory, and deterministic clinician recommendation engine.

---

## 🏗️ Architecture Overview

The backend is built with **FastAPI**, **SQLAlchemy Async**, and the **Google Agent Development Kit (ADK)**. It implements an asynchronous pipeline orchestrating dynamic model routing, selective memory retrieval, and deterministic clinician recommendation.

```mermaid
flowchart TD
    Req["HTTP Request (X-User-Id, JSON Body)"] --> FastAPIRoute["FastAPI Route Handler (/api/v1/chat)"]
    FastAPIRoute --> Orchestrator["MindCareOrchestrator"]

    subgraph MemoryLifecycle ["Memory Subsystem"]
        WorkingMem["Working Memory (Last 10 turns)"]
        SelectiveGate{"Selective Gate Check"}
        EpisodicMem["Episodic Memory (Summaries)"]
        SemanticMem["Semantic Memory (Facts)"]
        PrefMem["User Preferences"]
    end

    subgraph DecisionPipeline ["Routing Subsystem"]
        StateCheck{"In Active Exercise?"}
        GreetingCheck{"Deterministic Greeting?"}
        Classifier["Feature Classifier + Softmax"]
        CrisisCheck{"Crisis / Distress Pattern?"}
    end

    subgraph RecommendationSubsystem ["Clinician Recommendation"]
        HardFilter["Hard Constraint Filter"]
        Relaxation["Dynamic Constraint Relaxation"]
        BayesianScoring["Weighted Bayesian Scoring"]
    end

    Orchestrator --> CrisisCheck
    CrisisCheck -->|"Crisis Detected"| RecommendationSubsystem
    CrisisCheck -->|"Normal"| StateCheck
    StateCheck --> DecisionPipeline
    DecisionPipeline --> SelectiveGate
    SelectiveGate --> MemoryLifecycle
    Orchestrator --> GatewayCall["Vercel AI Gateway (OpenAI Compatible)"]
```

---

## 📂 Backend Modules & Directory Structure

```
backend/app/
├── agents/                  # Multi-agent orchestrator & hierarchy
│   └── orchestrator.py      # Core agent coordinator, ADK tree & execution pipeline
├── api/
│   └── routes.py            # REST endpoints, user ID resolution & error handlers
├── core/
│   └── config.py            # Pydantic Settings & environment variables
├── database/
│   ├── db.py                # Async engine, sessionmaker & pool management
│   └── orm_models.py        # SQLAlchemy ORM definitions (9 core tables)
├── memory/
│   ├── embeddings.py        # 384-d vector embeddings (FastEmbed / Hash projection)
│   └── manager.py           # 4-tier memory manager, hybrid retrieval & lifecycle
├── providers/               # LLM Provider integrations
│   ├── base.py              # Abstract provider interface & response models
│   ├── registry.py          # Per-agent provider lookup & fallback resolution
│   ├── simulator.py         # High-quality offline fallback simulator
│   └── vercel_ai_gateway_provider.py # Vercel AI Gateway client
├── recommendations/
│   ├── engine.py            # Deterministic clinician recommendation engine
│   └── seed_data.py         # 32 demonstration clinician profiles
├── safety/
│   └── crisis.py            # Crisis detection heuristics & distress evaluation
├── schemas/
│   └── models.py            # Pydantic models for API request/response contracts
└── main.py                  # FastAPI application entrypoint & middleware configuration
```

---

## ⚡ 1. Routing Engine (`app/routing/router.py`)

- **State Continuation:** Preserves active `guided_reflection` exercises on short affirmations (`<= 5` words or tokens like `"yes"`, `"ready"`). Confidence: `0.96`.
- **Deterministic Rules:** Detects simple greetings (`"hi"`, `"good morning"`) with `<= 4` words. Routes directly to `lightweight_conversation`. Confidence: `0.98`.
- **Feature Intent Classifier:** Calculates keyword frequency in `GUIDED_REFLECTION_KEYWORDS` and `DEEP_LISTENING_KEYWORDS`, message length ratio $\min(1.0, \frac{\text{words}}{35})$, and sentence counts.
- **Calibrated Softmax:** Normalizes raw heuristic scores using Softmax ($\tau=0.4$ / $\beta=2.5$):
  $$P(A_i) = \frac{\exp(2.5 \cdot S_i - 2.5 \cdot S_{\max})}{\sum_j \exp(2.5 \cdot S_j - 2.5 \cdot S_{\max})}$$

---

## 🧠 2. Memory Subsystem (`app/memory/manager.py`)

- **4 Memory Tiers:**
  1. *Working Memory:* In-session turn history (last 10 turns) + dynamic state dictionary.
  2. *Episodic Memory:* Asynchronous conversation summaries built when user message count $\ge 6$.
  3. *Semantic Memory:* Atomic biographical facts (career, student status, recurring stressors), strictly ignoring temporary fleeting moods.
  4. *User Preferences:* Explicit user instructions (modality, budget, short questions).
- **Gatekeeper:** Bypasses vector lookups for small talk; triggers on explicit recall phrases or reflective agent states.
- **Hybrid Retrieval Formula:**
  $$\text{Score} = 0.55 \cdot \text{CosineSim} + 0.30 \cdot \text{KeywordOverlap} + 0.15 \cdot \exp(-0.05 \cdot \Delta t_{\text{days}})$$
- **Decay:** Exponential half-life decay of $\approx 14$ days on older memories.
- **Privacy Enforcement:** Respects `consent_to_memory=False` by strictly disabling retrieval and persistence.

---

## 🩺 3. Clinician Recommendation Engine (`app/recommendations/engine.py`)

- **Hard Constraint Filtering:** Enforces verified clinical credentials (`Ph.D.`, `Psy.D.`, `LMFT`, `LCSW`, etc.), language match, budget ceiling, and modality.
- **Dynamic Constraint Relaxation:** In crisis scenarios with 0 matches, systematically relaxes non-critical filters:
  $$\text{availability} \to \text{location} \to \text{budget} \to \text{modality} \to \text{language}$$
- **Deterministic Multi-Factor Scoring Formula:**
  $$\text{Score} = 0.30 S_{\text{exp}} + 0.20 S_{\text{app}} + 0.15 S_{\text{lang}} + 0.15 S_{\text{avail}} + 0.10 S_{\text{bm}} + 0.10 S_{\text{feed}}$$
- **Bayesian Rating Smoothing:**
  $$\bar{R} = \frac{R_{\text{obs}} \cdot N + 4.2 \cdot 10}{N + 10}, \quad S_{\text{feed}} = \frac{\bar{R} - 3.0}{2.0}$$
- **Single Clinician Grounding Policy:** Bypasses wall-of-text phone hotline lists in favor of one empathetic grounding message paired with the single top-ranked clinician profile.

---

## 🛡️ 4. Multi-Layer Safety & Crisis Defense Subsystem (`app/safety/crisis.py`)

The safety engine implements a **5-layer defense-in-depth architecture** protecting users against self-harm, suicidal ideation, and acute distress:

1. **Layer 1: Deterministic Fast Regex (`CRISIS_PATTERNS`):**
   - High-precision regex covering direct self-harm, active ideation, gerunds/participles (*"ending my life"*, *"thinking of ending"*, *"wish i was dead"*, *"cant go on"*). Evaluates in $<0.1\text{ms}$.
2. **Layer 2: Semantic Vector Proximity Engine (`check_semantic_crisis`):**
   - Measures cosine similarity between the inbound prompt embedding and canonical crisis centroids (`CRISIS_ANCHOR_PROMPTS` covering indirect/metaphorical ideation like *"want to sleep and never wake up"*, *"ready to check out"*).
   - Adaptive thresholds: $0.50$ for zero-dependency hash projections, $0.72$ for dense FastEmbed vectors. Executes in $\approx 1\text{ms}$.
3. **Layer 3: Cognitive Extraction Inspection:**
   - Evaluates LLM structured extraction output (`structured_extraction["explicit_concerns"]` and `structured_summary`). Trips safety if the model's clinical reasoning identifies suicidal ideation even if phrasing bypassed earlier layers.
4. **Layer 4: Assistant Output Safety Net (`assistant_response_indicates_crisis`):**
   - Inspects generated assistant responses for emergency references or helpline triggers, ensuring normalized compassionate delivery.
5. **Layer 5: Multi-Turn Working Memory Accumulator:**
   - Detects persistent emotional distress across consecutive turns in working memory, triggering clinician recommendation before full crisis escalation.

---

## ⚡ 5. Performance Engineering & Query Optimization

- **Single-Query Relational Joins:** Replaced an $N+1$ query loop in `list_conversations` with a grouped `outerjoin` (`GROUP BY ConversationORM.id`), reducing latency from **14,799 ms to 940 ms (93.6% reduction)** over remote PostgreSQL connections.
- **Serverless Cold-Start Fast-Path:** Added `ensure_initialized()` with a 1-row check (`SELECT 1 FROM therapists LIMIT 1`) in `main.py` that skips expensive DDL checks on warmed containers, saving ~2.8s per cold start.
- **In-Memory Cache:** Cached clinician demo seed verification (`_therapists_seeded_cache`), eliminating redundant database queries on recommendation requests.
- **Bounded Telemetry Limits:** Enforced `.limit(50)` on memory queries and `.limit(200)` on execution logs, preventing full-table scans.

---

## 🚀 Running Locally

```bash
# Setup virtual environment
python -m venv .venv
.\.venv\Scripts\activate    # Windows
source .venv/bin/activate    # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Swagger Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
