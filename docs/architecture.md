# MindCare AI POC — System Architecture

## Overview
MindCare AI is an engineering proof-of-concept demonstrating:
1. **Three-Model Intelligent Routing** across Google Gemini, Groq Cloud, and OpenRouter.
2. **Multi-Layer Persistent Memory** with selective semantic + keyword + recency retrieval.
3. **Explainable Psychologist Recommendation Engine** using hard eligibility filters, semantic alignment, and deterministic weighted scoring.

## Architecture Diagram

```mermaid
flowchart TD
    UI[Next.js Frontend<br/>Chat / Observability / Memory / Therapists / Playground] --> API[FastAPI REST API /api/v1]
    API --> Safety[Deterministic Crisis Safety Check]
    Safety -->|Triggered| CrisisResp[Crisis Guidance Response]
    Safety -->|Safe| StateCheck[Working Memory & Conversation State]
    StateCheck --> Router[ModelRouter<br/>Deterministic + State + Classifier]
    Router --> MemMgr[MemoryManager<br/>Selective Retrieval Check]
    MemMgr -->|Retrieval Needed| Embed[FastEmbed BAAI/bge-small-en-v1.5]
    Embed --> DB[(Supabase PostgreSQL + pgvector)]
    MemMgr --> Orchestrator[Google ADK Agent Orchestrator]
    Orchestrator -->|lightweight_conversation| Gemini[GeminiProvider<br/>gemini-3.5-flash-lite]
    Orchestrator -->|deep_listening| Groq[GroqProvider<br/>openai/gpt-oss-20b]
    Orchestrator -->|guided_reflection| OpenRouter[OpenRouterProvider<br/>Gemma 4 26B A4B Free]
    Gemini & Groq & OpenRouter --> OutputVal[Output Validation & Structured Extraction]
    OutputVal --> Persist[Persist Messages, Logs & Extracted Memories]
    Persist --> DB
```
