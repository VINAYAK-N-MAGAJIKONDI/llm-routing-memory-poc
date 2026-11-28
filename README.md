# Multi-Agent LLM Routing, Multi-Layer Memory & Therapist Recommendation Engine (Technical POC)

A production-ready technical proof-of-concept demonstrating **intelligent multi-model LLM routing**, **four-tier persistent agent memory**, and an **explainable clinician recommendation engine**, deployed full-stack on **Vercel Services** (Next.js 16 + FastAPI) with **Supabase PostgreSQL**.

[![Live Production Demo](https://img.shields.io/badge/Production-Live-success?style=for-the-badge&logo=vercel)](https://llm-routing-memory-poc.vercel.app)
[![API Health](https://img.shields.io/badge/API_Health-200_OK-brightgreen?style=for-the-badge)](https://llm-routing-memory-poc.vercel.app/api/v1/health)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

---

## 🌟 Architecture Overview

```
                               ┌────────────────────────────────────────┐
                               │       Next.js 16 Frontend UI           │
                               │  (Chat, Memory Explorer, Observability)│
                               └──────────────────┬─────────────────────┘
                                                  │ HTTP (Fetch API)
                                                  ▼
                               ┌────────────────────────────────────────┐
                               │       Vercel Services Rewrites         │
                               │  /(.*) -> Frontend | /api/(.*) -> API  │
                               └──────────────────┬─────────────────────┘
                                                  │
                                                  ▼
                               ┌────────────────────────────────────────┐
                               │         FastAPI Backend Engine         │
                               │ (Uvicorn / Vercel Serverless Function) │
                               └─────────┬──────────────┬───────────────┘
                                         │              │
                   ┌─────────────────────┴──────┐       └─────────────────────┐
                   ▼                            ▼                             ▼
       ┌──────────────────────┐     ┌──────────────────────┐     ┌────────────────────────┐
       │   Multi-Model LLM    │     │  Multi-Tier Memory   │     │ Recommendation Engine  │
       │    Router & Agent    │     │   Manager (4 Tiers)  │     │ (Deterministic Scoring)│
       ├──────────────────────┤     ├──────────────────────┤     ├────────────────────────┤
       │ • Gemini Flash-Lite  │     │ 1. Working Memory    │     │ • Constraint Filtering │
       │ • Groq Llama / OSS   │     │ 2. Episodic Summary  │     │ • Semantic Alignment   │
       │ • OpenRouter Gemma   │     │ 3. Semantic Vectors  │     │ • Bayesian Feedback    │
       │ • Crisis Specialist  │     │ 4. User Preferences  │     │ • Single Recommendation│
       └──────────┬───────────┘     └──────────┬───────────┘     └───────────┬────────────┘
                  │                            │                             │
                  └────────────────────────────┼─────────────────────────────┘
                                               ▼
                               ┌───────────────────────────────┐
                               │  Supabase PostgreSQL Database │
                               │  (pgvector + 10 Data Tables)  │
                               └───────────────────────────────┘
```

---

## 🚀 Key Features

### 1. Intelligent Multi-Model LLM Routing
- **Lightweight Conversations:** Routed to fast, low-cost models (e.g. Google Gemini 2.5 Flash-Lite or Groq).
- **Complex Reasoning & Analysis:** Routed to deeper reasoning models.
- **Safety & Critical Routing:** High distress or crisis inputs are immediately routed to a dedicated safety specialist agent that generates an empathetic response and triggers the clinician matching algorithm.

### 2. Four-Tier Persistent Memory Architecture
1. **Working Memory:** In-memory conversation state tracking active intents, open topics, and session context.
2. **Episodic Memory:** Periodically summarized past conversations and interactions stored with temporal metadata.
3. **Semantic Memory:** Key personal facts, insights, and emotional patterns embedded with vector embeddings for cosine retrieval.
4. **User Preferences:** Explicit structured settings (e.g., preferred modality, language, therapist approach, budget).

### 3. Explainable Clinician Matching Engine
- Multi-factor deterministic ranking across candidate clinician profiles.
- **Hard Eligibility Filters:** Modality, language compatibility, budget ceiling, availability, credential verification.
- **Scoring Signals:** Semantic profile alignment, keyword expertise overlap, therapeutic approach match, and Bayesian-smoothed client feedback.
- **Crisis Response Policy:** When critical signals are detected, produces a single, empathetic, non-diagnostic response and recommends the top-matched clinician with full ranking rationale (no extraneous hotline dumps).

### 4. Full Developer Observability
- Live telemetry dashboard tracking token counts, inference latencies, model fallback events, and memory cache hit rates.

---

## 📁 Repository Structure

```
.
├── .vercel/                      # Vercel project configuration & linking
├── vercel.json                   # Polyglot monorepo Vercel Services configuration
├── backend/                      # FastAPI Backend
│   ├── app/
│   │   ├── agents/               # Orchestrator, crisis agent & specialized agents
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

Create a `.env` file in `backend/` or configure them in your Vercel Project Settings:

| Variable | Description | Default / Example |
| :--- | :--- | :--- |
| `DATABASE_URL` | PostgreSQL connection string with asyncpg driver | `postgresql+asyncpg://user:pass@host:5432/db` |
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

## 🚀 Production Deployment & Continuous Delivery (CI/CD)

The application is deployed to **Vercel** as a unified polyglot monorepo using **Vercel Services**:

- **Next.js Frontend:** Compiled and served via Vercel Edge/Serverless infrastructure.
- **FastAPI Backend:** Built and deployed as a high-performance Python serverless function.
- **Path Routing:** Configured in `vercel.json` (`/api/(.*)` routes to FastAPI, while `/(.*)` routes to Next.js).

### Method A: Automated GitHub Deployment (Recommended)

Any commit pushed to the `main` branch of this repository automatically triggers a build and production promotion on Vercel:

```bash
# Stage any updates
git add .

# Commit your changes
git commit -m "feat: enhance recommendation ranking"

# Push to GitHub -> Vercel builds & deploys automatically!
git push origin main
```

To monitor builds, visit the [Vercel Dashboard](https://vercel.com).

### Method B: Manual CLI Deployment

Deploy changes directly from your terminal using the Vercel CLI:

```bash
# Deploy to production
npx -y vercel@latest deploy --prod --yes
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
