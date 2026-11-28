# Multi-Agent LLM Routing, Multi-Layer Memory & Therapist Recommendation Engine (Technical POC)

A production-ready technical proof-of-concept demonstrating **intelligent multi-model LLM routing**, **four-tier persistent agent memory**, and an **explainable clinician recommendation engine**, deployed full-stack on **Vercel Services** (Next.js 16 + FastAPI) with **Supabase PostgreSQL**.

[![Live Production Demo](https://img.shields.io/badge/Production-Live-success?style=for-the-badge&logo=vercel)](https://llm-routing-memory-poc.vercel.app)
[![API Health](https://img.shields.io/badge/API_Health-200_OK-brightgreen?style=for-the-badge)](https://llm-routing-memory-poc.vercel.app/api/v1/health)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-blue?style=for-the-badge&logo=github)](https://github.com/VINAYAK-N-MAGAJIKONDI/llm-routing-memory-poc)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

---

## 📑 Table of Contents
1. [End-to-End System Architecture](#-end-to-end-system-architecture)
2. [Deep Dive: Intelligent Multi-Model Routing Engine](#-deep-dive-intelligent-multi-model-routing-engine)
3. [Deep Dive: Four-Tier Persistent Memory System](#-deep-dive-four-tier-persistent-memory-system)
4. [Deep Dive: Clinician Recommendation & Safety Engine](#-deep-dive-clinician-recommendation--safety-engine)
5. [Repository Structure](#-repository-structure)
6. [Local Development Setup](#-local-development-setup)
7. [Environment Variables Reference](#-environment-variables-reference)
8. [Production Deployment & CI/CD](#-production-deployment--cicd)
9. [API Endpoints Reference](#-api-endpoints-reference)

---

## 🏛️ End-to-End System Architecture

```
                               ┌────────────────────────────────────────────────────────┐
                               │                 Next.js 16 Frontend UI                 │
                               │   • Chat Workspace (SSE Streaming & Real-time Routing) │
                               │   • Multi-Layer Memory Explorer (Working/Episodic/...) │
                               │   • Observability Dashboard & Telemetry Panel          │
                               │   • Therapist Directory & Filter System                │
                               └───────────────────────────┬────────────────────────────┘
                                                           │ HTTP Fetch API (/api/v1/*)
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │                Vercel Services Layer                   │
                               │       • /(.*)       -> Next.js App Router (Frontend)   │
                               │       • /api/(.*)   -> FastAPI Uvicorn ASGI (Backend)  │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │                 FastAPI Backend Service                │
                               │  (Authentication, Rate Limiting, Async SQLAlchemy)    │
                               └──────────────┬──────────────────────────┬──────────────┘
                                              │                          │
                        ┌─────────────────────┴──────┐     ┌─────────────┴──────────────┐
                        ▼                            ▼     ▼                            ▼
        ┌──────────────────────────────┐ ┌──────────────────────────────┐ ┌──────────────────────────────┐
        │   Multi-Model LLM Router     │ │    4-Tier Memory Manager     │ │   Clinician Matching Engine  │
        ├──────────────────────────────┤ ├──────────────────────────────┤ ├──────────────────────────────┤
        │ • State Continuation Check   │ │ 1. Working Memory (Session)  │ │ • Hard Constraint Filter     │
        │ • Safety / Distress Scanner  │ │ 2. Episodic Memory (Summary) │ │ • Semantic Embeddings Match  │
        │ • Reflection Keyword Matcher │ │ 3. Semantic Memory (pgvector)│ │ • Bayesian Feedback Rating   │
        │ • Intent & Complexity Scorer │ │ 4. User Explicit Preferences │ │ • Graceful Fallback Cascade  │
        │ • Fallback Provider Chaining │ │ • Selective Retrieval Filter │ │ • Explainable Scoring Breakdown│
        └──────────────┬───────────────┘ └──────────────┬───────────────┘ └──────────────┬───────────────┘
                       │                                │                                │
                       │           ┌────────────────────┴────────────────────────────────┘
                       │           ▼
                       │ ┌──────────────────────────────────────────────────────────────┐
                       │ │                 Supabase PostgreSQL Database                 │
                       │ │ • 10 Relational Tables (Users, Convs, Messages, Memories)    │
                       │ │ • pgvector Vector Store (384-dim BAAI/bge-small-en-v1.5)     │
                       │ │ • 32 Synthetic Demonstration Clinician Profiles              │
                       │ └──────────────────────────────────────────────────────────────┘
                       ▼
        ┌───────────────────────────────────────────────────────────────┐
        │                 Inference & Provider Gateways                 │
        │ • Google Gemini 2.5 Flash-Lite (Fast, lightweight dialogues)  │
        │ • Groq Cloud / Llama 70B (High-throughput deep listening)     │
        │ • OpenRouter / Gemma 26B (Structured reasoning fallback)      │
        │ • Deterministic Safety Specialist (Grounded crisis response)  │
        └───────────────────────────────────────────────────────────────┘
```

---

## 🔀 Deep Dive: Intelligent Multi-Model Routing Engine

The routing subsystem (`backend/app/routing/router.py` & `backend/app/agents/orchestrator.py`) eliminates reliance on a monolithic LLM by classifying user intent and message complexity before execution, matching each turn to the optimal model based on **cost, latency, context depth, and safety requirements**.

```
[Inbound User Message]
          │
          ▼
┌─────────────────────────────────┐
│ 1. State Continuation Check     │──(In active CBT/Reflection exercise & short reply?)──► [Guided Reflection Agent]
└────────────────┬────────────────┘                                                         (Groq Llama / Gemini)
                 │ No
                 ▼
┌─────────────────────────────────┐
│ 2. Safety & Distress Evaluation │──(Crisis / Self-Harm / Explicit Therapist Intent?)───► [Crisis Specialist Agent]
└────────────────┬────────────────┘                                                         (Deterministic Safety Model)
                 │ No
                 ▼
┌─────────────────────────────────┐
│ 3. Guided Reflection Matcher    │──(Keywords: "cbt", "reframe", "thought pattern"...)──► [Guided Reflection Agent]
└────────────────┬────────────────┘                                                         (Groq Llama / Gemini)
                 │ No
                 ▼
┌─────────────────────────────────┐
│ 4. Deep Listening Matcher       │──(Keywords: "burnout", "overwhelmed", "grief"...)────► [Deep Listening Agent]
└────────────────┬────────────────┘                                                         (DeepSeek / Llama 70B)
                 │ No
                 ▼
┌─────────────────────────────────┐
│ 5. Lightweight Conversation     │──(Greetings, small talk, quick check-ins)───────────► [Lightweight Agent]
└─────────────────────────────────┘                                                         (Gemini 2.5 Flash-Lite)
```

### Routing Hierarchy & Evaluation Pipeline

1. **State Continuation Rule (`state_continuation`):**
   - If the user is inside an ongoing multi-step guided cognitive exercise and provides short confirmation tokens (`"yes"`, `"ok"`, `"ready"`, `"sure"`), the router preserves context and maintains the `guided_reflection` specialist without re-evaluating.
2. **Safety & Crisis Evaluation (`assess_critical_situation`):**
   - High-distress expressions, suicide/self-harm signals, or explicit requests for clinical help bypass standard conversational LLMs entirely.
   - The router invokes the dedicated **Crisis Specialist Agent**, preventing model hallucinations and executing an immediate empathetic grounding message paired with clinician matching.
3. **Structured Exercise Matcher (`keyword_match`):**
   - Triggered by cognitive reframing terms (`"cbt"`, `"reframe"`, `"thought record"`, `"challenge my thought"`). Routes to structured reflection prompts.
4. **Deep Listening Matcher (`keyword_match`):**
   - Triggered by emotional vulnerability terms (`"overwhelmed"`, `"burnout"`, `"heartbroken"`, `"anxiety"`, `"lonely"`). Routes to models optimized for empathetic reasoning.
5. **Lightweight Conversation Default (`fast_default`):**
   - Greetings (`"hi"`, `"good morning"`, `"thanks"`) and short status messages route to ultra-fast, low-cost models (Gemini Flash-Lite), minimizing latency (p50 < 400ms) and token spend.

### Model Tiers & Fallback Chaining

```
Primary: Vercel AI Gateway / Gemini 2.5 Flash-Lite
    │
    ▼ (On rate limit / 5xx error)
Secondary: Groq Cloud (DeepSeek-R1 Distill Llama 70B)
    │
    ▼ (On timeout / provider failure)
Tertiary Fallback: OpenRouter (Meta-Llama 3.3 70B Instruct / Local Simulator)
```

Each execution records prompt tokens, completion tokens, latency (ms), and fallback events into `model_execution_logs` for developer observability.

---

## 🧠 Deep Dive: Four-Tier Persistent Memory System

The memory subsystem (`backend/app/memory/manager.py` & `backend/app/memory/embeddings.py`) provides persistent state awareness across turns and sessions without exceeding token budgets or creating prompt bloat.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            FOUR-TIER MEMORY MODEL                           │
├──────────────────────┬──────────────────────────────────────────────────────┤
│ Tier 1: Working      │ • In-session transient state & turn-by-turn history  │
│         Memory       │ • Active exercise flags, current emotional tone       │
├──────────────────────┼──────────────────────────────────────────────────────┤
│ Tier 2: Episodic     │ • Asynchronous summaries of past conversations       │
│         Memory       │ • Temporal tags ("3 days ago"), key event markers    │
├──────────────────────┼──────────────────────────────────────────────────────┤
│ Tier 3: Semantic     │ • Atomic personal facts, life events, core triggers  │
│         Memory       │ • 384-dimensional dense vector embeddings            │
│                      │ • Hybrid search: Cosine similarity + Keyword overlap │
│                      │ • Exponential recency decay: exp(-0.05 * age_in_days)│
├──────────────────────┼──────────────────────────────────────────────────────┤
│ Tier 4: User         │ • Explicit structured profile preferences            │
│         Preferences  │ • Language, budget ceiling, modality, approach       │
└──────────────────────┴──────────────────────────────────────────────────────┘
```

### Selective Memory Retrieval Pipeline

Retrieving memory on every turn wastes tokens and degrades response speed. The memory manager enforces a gatekeeper check:

1. **Gatekeeper Check (`should_retrieve_memory`):**
   - Returns `False` for basic greetings, closing remarks, and short replies (`"hi"`, `"ok"`, `"thanks"`), saving roundtrips.
   - Returns `True` when memory triggers appear (`"remember"`, `"last time"`, `"told you"`, `"about my..."`) or when message length exceeds 10 words with reflective context.
2. **Hybrid Scoring Function:**
   $$\text{Combined Score} = 0.60 \cdot \text{CosineSim}(v_q, v_m) + 0.25 \cdot \text{KeywordOverlap}(q, m) + 0.15 \cdot e^{-0.05 \cdot \Delta t_{\text{days}}}$$
   - **Cosine Similarity:** Uses dense vector representations from `BAAI/bge-small-en-v1.5`.
   - **Keyword Overlap:** Jaccard-like token overlap on clinical and biographical entities.
   - **Recency Decay:** Exponential half-life decay ($\approx 14$ days) prioritizing recent milestones.
3. **Budgeted Prompt Injection:**
   - Top-scoring memory items are injected into the agent system prompt under a strict token ceiling ($\le 800$ tokens), separating episodic background from explicit preferences.
4. **Asynchronous Fact Extraction:**
   - After a turn completes, an asynchronous background task analyzes user messages to identify new facts (e.g. *"I work as a software engineer"* or *"I am dealing with insomnia"*), vectorizes them, and persists them into `semantic_memories`.

---

## 🩺 Deep Dive: Clinician Recommendation & Safety Engine

The recommendation engine (`backend/app/recommendations/engine.py`) matches users with candidate clinicians through **deterministic, explainable multi-factor scoring**, completely separating algorithmic matching from unconstrained LLM generation.

```
[User Concerns & Context]
          │
          ▼
┌─────────────────────────────────┐
│ Stage 1: Hard Constraint Filter │──(Eliminates unqualified / out-of-budget profiles)
└────────────────┬────────────────┘
                 │ Eligible Candidates
                 ▼
┌─────────────────────────────────┐
│ Stage 2: Multi-Factor Scoring   │──(Computes deterministic weighted compatibility score)
└────────────────┬────────────────┘
                 │ Ranked Clinicians
                 ▼
┌─────────────────────────────────┐
│ Stage 3: Crisis Check           │
└───────┬─────────────────┬───────┘
        │ Normal Chat     │ High Distress / Crisis
        ▼                 ▼
[Top-N Directory]   [Single Top Clinician + Grounded Empathetic Message]
```

### Stage 1: Hard Constraint Eligibility Filtering (`filter_candidates`)
Every candidate profile is evaluated against non-negotiable filters:
- **Valid Professional Credentials:** Verifies degree tokens (`Ph.D.`, `Psy.D.`, `LMFT`, `LCSW`, `LPC`, `LMHC`, `M.A.`, `M.S.`, `MSW`).
- **Language Match:** Candidate must be fluent in the user's preferred language.
- **Budget Ceiling:** `clinician.fee <= user.max_budget`.
- **Modality Match:** `online`, `in-person`, or `hybrid`.
- **Availability Match:** Schedule compatibility (`weekday evenings`, `weekends`, `flexible`).

### Stage 2: Deterministic Weighted Compatibility Formula
Candidates passing hard filters are scored using a deterministic formula ($\text{Score} \in [0.0, 1.0]$):

$$\text{Compatibility Score} = w_{\text{exp}} S_{\text{exp}} + w_{\text{app}} S_{\text{app}} + w_{\text{lang}} S_{\text{lang}} + w_{\text{avail}} S_{\text{avail}} + w_{\text{bm}} S_{\text{bm}} + w_{\text{feed}} S_{\text{feed}}$$

| Component | Default Weight | Scoring Signal & Formula |
| :--- | :---: | :--- |
| **Expertise ($S_{\text{exp}}$)** | **35%** | $0.65 \cdot \text{CosineSim}(\vec{q}, \vec{p}) + 0.35 \cdot \frac{\text{Matching Keywords}}{\min(3, \text{Expertise Tags})}$ |
| **Approach ($S_{\text{app}}$)** | **20%** | $1.0$ if user's preferred approach (CBT, DBT, Psychodynamic, ACT) matches; $0.25$ baseline |
| **Language ($S_{\text{lang}}$)** | **15%** | $1.0$ for exact language fluency match; $0.0$ if missing |
| **Availability ($S_{\text{avail}}$)** | **10%** | $1.0$ for matching time slots; $0.7$ for flexible |
| **Budget & Modality ($S_{\text{bm}}$)** | **10%** | $0.6 \cdot \max\left(0, \min\left(1, \frac{\text{Budget} - \text{Fee}}{\text{Budget}} + 0.5\right)\right) + 0.4 \cdot \text{ModalityOK}$ |
| **Feedback ($S_{\text{feed}}$)** | **10%** | Bayesian-smoothed client rating: $\frac{R \cdot N + R_0 \cdot M}{N + M}$ ($R_0=4.2, M=10$) |

### Stage 3: Graceful Constraint Relaxation (Crisis Fallback)
In acute distress situations, leaving a user with zero matches due to strict budget or time filters is clinically unacceptable. When zero clinicians pass hard filters, the engine gracefully relaxes constraints in strict order:
$$\text{Availability} \longrightarrow \text{Location} \longrightarrow \text{Budget} \longrightarrow \text{Modality} \longrightarrow \text{Language}$$
Relaxed filters are explicitly flagged in the decision log: *(e.g. "Relaxed constraints to ensure support: budget, availability")*.

### Stage 4: Single Empathetic Recommendation Policy
When critical signals are detected:
- **No generic hotline dumps:** Rather than emitting wall-of-text phone lists, the system returns **one warm, empathetic grounding message**.
- **Top-1 Clinician Recommendation:** Attaches the single highest-scoring clinician with full ranking rationale, margin over the runner-up clinician, and feature breakdown.

---

## 📁 Repository Structure

```
.
├── .vercel/                      # Vercel project linking configuration
├── vercel.json                   # Polyglot monorepo Vercel Services configuration
├── backend/                      # FastAPI Backend
│   ├── app/
│   │   ├── agents/               # Multi-agent orchestrator & crisis specialist
│   │   ├── api/                  # REST API routes and dependency injection
│   │   ├── core/                 # App settings, environment & configuration
│   │   ├── database/             # SQLAlchemy async engine, session factory & ORM
│   │   ├── memory/               # 4-tier memory manager & embeddings service
│   │   ├── providers/            # LLM provider clients (Gemini, Groq, OpenRouter)
│   │   ├── recommendations/      # Clinician matching engine & demonstration dataset
│   │   ├── safety/               # Crisis detection heuristics & safety rules
│   │   ├── schemas/              # Pydantic models & request/response contracts
│   │   └── main.py               # FastAPI application entrypoint
│   ├── migrations/               # PostgreSQL DDL migrations
│   ├── requirements.txt          # Python dependencies
│   └── README.md                 # Backend documentation
├── frontend/                     # Next.js 16 Frontend
│   ├── app/                      # Next.js App Router (layout, page, global styles)
│   ├── components/               # React components
│   │   ├── ChatWorkspace.tsx     # Interactive multi-agent chat interface
│   │   ├── MemoryExplorer.tsx    # Multi-tier memory inspection panel
│   │   ├── ObservabilityDashboard.tsx # Metrics and telemetry charts
│   │   ├── TherapistDiscovery.tsx# Clinician directory & filter interface
│   │   └── TherapistModal.tsx    # Detailed clinician profile modal
│   ├── services/                 # API client & fetch wrappers
│   ├── types/                    # TypeScript interfaces & types
│   ├── package.json              # Node.js dependencies & scripts
│   └── README.md                 # Frontend documentation
└── README.md                     # Root technical documentation
```

---

## 🛠️ Local Development Setup

### Prerequisites
- **Python:** 3.11 or 3.12
- **Node.js:** 18.x, 20.x, or 22.x
- **PostgreSQL / Supabase:** (Optional for local testing; SQLite fallback is supported)

### 1. Backend Setup

```bash
cd backend

# Create and activate virtual environment
python -m venv .venv

# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run backend development server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The backend API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 2. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Run frontend development server
npm run dev -- -p 3000
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

---

## ⚙️ Environment Variables Reference

| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `DATABASE_URL` | PostgreSQL connection string with asyncpg | `postgresql+asyncpg://user:pass@host:5432/db` |
| `SUPABASE_URL` | Supabase API URL | `https://<ref>.supabase.co` |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase Service Role Key | `<supabase-key>` |
| `AI_GATEWAY_API_KEY` | Vercel AI Gateway / OpenRouter Key | `<gateway-key>` |
| `AI_GATEWAY_BASE_URL` | Base URL for LLM Gateway calls | `https://gateway.ai.cloudflare.com/...` |
| `GEMINI_API_KEY` | Google Gemini API Key | `<gemini-key>` |
| `GROQ_API_KEY` | Groq Cloud API Key | `<groq-key>` |
| `OPENROUTER_API_KEY` | OpenRouter API Key | `<openrouter-key>` |
| `MODEL_LIGHTWEIGHT` | Lightweight model identifier | `google/gemini-2.5-flash-lite` |
| `MODEL_REASONING` | Advanced reasoning model identifier | `groq/deepseek-r1-distill-llama-70b` |
| `MODEL_FALLBACK` | Safe fallback model identifier | `openrouter/meta-llama/llama-3.3-70b-instruct` |

---

## 🚀 Production Deployment & CI/CD

The application is deployed on **Vercel** as a unified polyglot monorepo using **Vercel Services**:
- **Next.js Frontend:** Compiled and served via Vercel Edge/Serverless infrastructure.
- **FastAPI Backend:** Built and deployed as a high-performance Python serverless function.
- **Path Routing:** Configured in `vercel.json` (`/api/(.*)` routes to FastAPI, while `/(.*)` routes to Next.js).

### Continuous Delivery (GitHub CI/CD)
The repository is hosted at [https://github.com/VINAYAK-N-MAGAJIKONDI/llm-routing-memory-poc](https://github.com/VINAYAK-N-MAGAJIKONDI/llm-routing-memory-poc).

Any commit pushed to `main` automatically triggers a build and production deployment on Vercel:

```bash
git add .
git commit -m "feat: improve memory extraction heuristics"
git push origin main
```

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service health, DB connectivity, and active LLM providers |
| `POST` | `/api/v1/chat` | Send message, execute multi-agent routing & retrieve response |
| `GET` | `/api/v1/conversations` | List conversation summaries for the authenticated user |
| `GET` | `/api/v1/conversations/{id}` | Retrieve full message history and metadata for a conversation |
| `GET` | `/api/v1/memories` | List working, episodic, semantic, and preference memories |
| `POST` | `/api/v1/memories/search` | Execute vector similarity search across semantic memory |
| `GET` | `/api/v1/therapists` | Query candidate clinician profiles with filters |
| `POST` | `/api/v1/recommendations/match` | Run multi-factor matching engine and return scored recommendations |
| `GET` | `/api/v1/observability/metrics` | Retrieve real-time latency, token usage, and routing distribution |

---

## 📄 License & Disclaimer

This project is open-source under the **MIT License**.

> **Note:** Clinician profiles used in this POC are synthetic demonstration records for technical benchmarking and do not represent medical advice or real healthcare providers.
