# Free-Tier Cloud Deployment Guide

## 1. Database: Supabase Free PostgreSQL + pgvector
1. Create a free project at [supabase.com](https://supabase.com).
2. Open the **SQL Editor** and run [`backend/migrations/001_initial_schema.sql`](../backend/migrations/001_initial_schema.sql).
3. Copy your **Session/Transaction Pooler** PostgreSQL connection string (`SUPABASE_DATABASE_URL`, e.g. `postgresql://postgres.[ref]:[password]@aws-0-[region].pooler.supabase.com:6543/postgres`), plus `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `SUPABASE_SERVICE_ROLE_KEY`.

## 2. Backend: Render Free Web Service
1. Push this repository to GitHub (the root `.gitignore` excludes `.env`, `.venv`, and `node_modules`).
2. Create a **New Blueprint** on [render.com](https://render.com) pointing to this repository (`render.yaml` at root), or deploy a Python Web Service with Root Directory `backend`.
3. Configure environment variables in Render:
   - `AI_GATEWAY_API_KEY`: your Vercel AI Gateway API key (`vck_...`)
   - `SUPABASE_DATABASE_URL`: your Supabase connection string
   - `ALLOWED_ORIGINS`: your Vercel frontend URL (e.g. `https://your-project.vercel.app`)
   - `SIMULATION_MODE`: `auto`
   - *Note on Render 512MB RAM free tier:* `render.yaml` defaults `EMBEDDING_PROVIDER=hash` to fit cleanly inside 512MB RAM without ONNX OOM crashes. On instances with >=1GB RAM, set `EMBEDDING_PROVIDER=fastembed`.

## 3. Frontend: Vercel Hobby Free Tier
1. Deploy `frontend/` to Vercel (either via GitHub import with Root Directory `frontend` or `vercel --prod` from `frontend/`).
2. Set `NEXT_PUBLIC_API_URL` to your live Render backend URL (e.g. `https://llm-routing-memory-poc-backend.onrender.com`).
3. Redeploy so the browser bundles the production backend URL.

## Free-Tier Limitations
- Render Free Web Services spin down after 15 minutes of inactivity (~30–60s cold start).
- Supabase Free databases pause after 7 days of inactivity.
- Free-tier LLM gateway rate limits and fallbacks are captured explicitly in AI Observability.
