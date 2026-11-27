-- LLM Routing, Multi-Layer Memory & Critical Support POC - Supabase PostgreSQL + pgvector Migration
-- Run in Supabase SQL Editor or via psql

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Users
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email TEXT UNIQUE NOT NULL,
    display_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. User Preferences (Profile / Explicit Preference Memory)
CREATE TABLE IF NOT EXISTS user_preferences (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    preference_key TEXT NOT NULL,
    preference_value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, preference_key)
);

-- 3. Conversations (Working Memory Metadata)
CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New Conversation',
    active_agent TEXT NOT NULL DEFAULT 'lightweight_conversation',
    conversation_state JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_generated BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Messages
CREATE TABLE IF NOT EXISTS messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    selected_agent TEXT,
    selected_provider TEXT,
    selected_model TEXT,
    routing_reason TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    latency_ms DOUBLE PRECISION,
    memory_retrieved BOOLEAN NOT NULL DEFAULT FALSE,
    memory_included BOOLEAN NOT NULL DEFAULT FALSE,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Episodic Memories (Previous Conversation Summaries)
CREATE TABLE IF NOT EXISTS episodic_memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    summary TEXT NOT NULL,
    topics JSONB NOT NULL DEFAULT '[]'::jsonb,
    entities JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding vector(384),
    consent_status TEXT NOT NULL DEFAULT 'granted',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 6. Semantic Memories (Personal Knowledge & Procedural Preferences)
CREATE TABLE IF NOT EXISTS semantic_memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    memory_content TEXT NOT NULL,
    memory_category TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'explicit_user_statement',
    source_conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    source_message_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding vector(384),
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.9,
    consent_status TEXT NOT NULL DEFAULT 'granted',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ
);

-- 7. Memory Retrieval Logs
CREATE TABLE IF NOT EXISTS memory_retrieval_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    message_id UUID REFERENCES messages(id) ON DELETE SET NULL,
    query_text TEXT NOT NULL,
    retrieval_needed BOOLEAN NOT NULL DEFAULT FALSE,
    retrieved_memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    retrieval_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
    retrieval_reason TEXT NOT NULL,
    context_included BOOLEAN NOT NULL DEFAULT FALSE,
    retrieval_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 8. Model Execution Logs
CREATE TABLE IF NOT EXISTS model_execution_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    message_id UUID REFERENCES messages(id) ON DELETE SET NULL,
    agent TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    routing_reason TEXT NOT NULL,
    routing_confidence DOUBLE PRECISION,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    memory_retrieval_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_request_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    fallback_from_provider TEXT,
    fallback_from_model TEXT,
    error_status TEXT,
    simulation_mode BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 9. Fictional Therapist Profiles (Demonstration Dataset)
CREATE TABLE IF NOT EXISTS therapists (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    credentials TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'fictional_demo_unverified',
    experience_years INTEGER NOT NULL,
    languages JSONB NOT NULL DEFAULT '[]'::jsonb,
    expertise JSONB NOT NULL DEFAULT '[]'::jsonb,
    approaches JSONB NOT NULL DEFAULT '[]'::jsonb,
    modalities JSONB NOT NULL DEFAULT '[]'::jsonb,
    fee DOUBLE PRECISION NOT NULL,
    availability TEXT NOT NULL,
    location TEXT NOT NULL,
    profile_description TEXT NOT NULL,
    professional_experience TEXT NOT NULL,
    client_feedback_score DOUBLE PRECISION,
    client_feedback_count INTEGER NOT NULL DEFAULT 0,
    is_fictional_demo BOOLEAN NOT NULL DEFAULT TRUE,
    embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 10. Recommendation Events
CREATE TABLE IF NOT EXISTS recommendation_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    message_id UUID REFERENCES messages(id) ON DELETE SET NULL,
    trigger_reason TEXT,
    preferences_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    recommended_therapist_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    ranking_scores JSONB NOT NULL DEFAULT '[]'::jsonb,
    recommendation_payload JSONB,
    ranking_version TEXT NOT NULL DEFAULT 'v1.0',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE recommendation_events ADD COLUMN IF NOT EXISTS conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL;
ALTER TABLE recommendation_events ADD COLUMN IF NOT EXISTS message_id UUID REFERENCES messages(id) ON DELETE SET NULL;
ALTER TABLE recommendation_events ADD COLUMN IF NOT EXISTS trigger_reason TEXT;
ALTER TABLE recommendation_events ADD COLUMN IF NOT EXISTS recommendation_payload JSONB;

-- Indexes
CREATE INDEX IF NOT EXISTS idx_user_preferences_user ON user_preferences(user_id);
CREATE INDEX IF NOT EXISTS idx_conversations_user_updated ON conversations(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_created ON messages(conversation_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_episodic_user_created ON episodic_memories(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_semantic_user_category ON semantic_memories(user_id, memory_category);
CREATE INDEX IF NOT EXISTS idx_memory_logs_user_created ON memory_retrieval_logs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_model_logs_user_created ON model_execution_logs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_recommendation_events_user ON recommendation_events(user_id, created_at DESC);

-- Vector similarity indexes (HNSW works even on empty tables)
CREATE INDEX IF NOT EXISTS idx_episodic_embedding ON episodic_memories USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_semantic_embedding ON semantic_memories USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_therapists_embedding ON therapists USING hnsw (embedding vector_cosine_ops);

-- Row Level Security (RLS)
ALTER TABLE user_preferences ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE episodic_memories ENABLE ROW LEVEL SECURITY;
ALTER TABLE semantic_memories ENABLE ROW LEVEL SECURITY;
ALTER TABLE memory_retrieval_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_execution_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE recommendation_events ENABLE ROW LEVEL SECURITY;

-- Policies for Supabase Auth JWT (auth.uid() = user_id)
DROP POLICY IF EXISTS user_preferences_isolation ON user_preferences;
CREATE POLICY user_preferences_isolation ON user_preferences
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS conversations_isolation ON conversations;
CREATE POLICY conversations_isolation ON conversations
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS messages_isolation ON messages;
CREATE POLICY messages_isolation ON messages
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS episodic_memories_isolation ON episodic_memories;
CREATE POLICY episodic_memories_isolation ON episodic_memories
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS semantic_memories_isolation ON semantic_memories;
CREATE POLICY semantic_memories_isolation ON semantic_memories
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS memory_logs_isolation ON memory_retrieval_logs;
CREATE POLICY memory_logs_isolation ON memory_retrieval_logs
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS model_logs_isolation ON model_execution_logs;
CREATE POLICY model_logs_isolation ON model_execution_logs
    FOR ALL USING (auth.uid() = user_id);

DROP POLICY IF EXISTS recommendation_events_isolation ON recommendation_events;
CREATE POLICY recommendation_events_isolation ON recommendation_events
    FOR ALL USING (auth.uid() = user_id);

-- Default demo user seed (optional)
INSERT INTO users (id, email, display_name)
VALUES
    ('00000000-0000-0000-0000-000000000001', 'demo@local.poc', 'Demo User A'),
    ('00000000-0000-0000-0000-000000000002', 'demo-b@local.poc', 'Demo User B')
ON CONFLICT (id) DO NOTHING;
