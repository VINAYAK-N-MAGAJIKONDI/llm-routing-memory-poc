# MindCare AI — Model Routing, Multi-Layer Memory & Psychologist Recommendation POC

A full-stack engineering proof-of-concept demonstrating:
1. **Three-Model Intelligent Routing** (Google Gemini Flash-Lite, Groq GPT-OSS 20B, OpenRouter Gemma 4 26B A4B Free) orchestrated with Google ADK.
2. **Multi-Layer Persistent LLM Memory** (Working, Episodic, Semantic, and Explicit Profile Preferences) with selective semantic retrieval (`BAAI/bge-small-en-v1.5` + `pgvector`).
3. **Explainable Psychologist Recommendation Engine** over 32 fictional demonstration therapist profiles with hard eligibility filtering and deterministic weighted scoring.
4. **Developer Observability & System Playground** displaying exact models, real token usage, latencies, fallbacks, and memory retrieval events.

## Quick Start (Local)

### 1. Backend (FastAPI + Python 3.12)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
*Without API keys, the backend runs in a clearly marked **Simulation Mode** (`SIMULATION_MODE=auto`) and stores data in local SQLite (`mindcare_local.db`) so every feature can be evaluated locally.*
*To connect live providers & Supabase PostgreSQL:* copy `.env.example` to `.env`, set `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, and `SUPABASE_DATABASE_URL`, and run `backend/migrations/001_initial_schema.sql` in Supabase.

### 2. Frontend (Next.js + Tailwind + Recharts)
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000).

### 3. Automated Tests
```bash
cd backend
pytest -v
```

## Documentation
- [System Architecture](docs/architecture.md)
- [Three-Model Routing](docs/routing.md)
- [Multi-Layer Memory & Retrieval](docs/memory-design.md)
- [Psychologist Recommendation Engine](docs/recommendation-engine.md)
- [Free-Tier Deployment Guide](docs/deployment.md)
