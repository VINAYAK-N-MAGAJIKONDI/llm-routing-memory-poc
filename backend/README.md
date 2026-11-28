# Backend Engine: Multi-Agent LLM Routing & Memory

The backend service is built with **FastAPI** and **SQLAlchemy (Async)**, providing high-throughput multi-model LLM orchestration, 4-tier persistent memory, and deterministic clinician recommendation.

---

## 🏗️ Architecture & Modules

```
app/
├── agents/                  # Multi-agent orchestration
│   ├── orchestrator.py      # Core agent coordinator & routing logic
│   ├── crisis_agent.py      # Safety protocol & single clinician recommendation handler
│   └── specialized_agents.py# Specialized agents (CBT, mindfulness, intake)
├── api/
│   └── routes.py            # API endpoints with dependency injection & rate limiting
├── core/
│   └── config.py            # Pydantic Settings & environment validation
├── database/
│   ├── db.py                # Async database engine & session dependency
│   └── orm_models.py        # SQLAlchemy models (Conversations, Messages, Memories, Therapists)
├── memory/
│   ├── manager.py           # 4-tier memory manager (Working, Episodic, Semantic, Preferences)
│   └── embeddings.py        # Vector embedding generation & cosine similarity calculations
├── providers/               # LLM Provider integrations
│   ├── base.py              # Base LLM provider interface
│   ├── gemini_provider.py   # Google Gemini API adapter
│   ├── groq_provider.py     # Groq Cloud API adapter
│   ├── openrouter_provider.py# OpenRouter API adapter
│   └── vercel_ai_gateway_provider.py # Vercel AI Gateway adapter
├── recommendations/
│   ├── engine.py            # Clinician matching engine with deterministic scoring
│   └── seed_data.py         # 32 demonstration clinician profiles
├── safety/
│   └── crisis.py            # Non-diagnostic safety detection & distress evaluation
├── schemas/
│   └── models.py            # Pydantic schemas for API requests & responses
└── main.py                  # FastAPI application entrypoint & middleware configuration
```

---

## 🚀 Local Development

### Virtual Environment Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### Running the Server

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Interactive OpenAPI Swagger documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Alternative ReDoc documentation: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 🧪 Testing

```bash
# Run pytest suite
pytest -v
```

---

## ☁️ Serverless Deployment on Vercel

The backend runs as a Vercel Serverless Function via the entrypoint `app/main.py` defined in `vercel.json`:
- Dynamic database connections use async connection pooling.
- Fast startup times with deferred initialization on first request.
- Automatic rate-limiting via SlowAPI middleware.
