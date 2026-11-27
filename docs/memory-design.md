# Multi-Layer Memory & Retrieval Design

## Memory Layers
1. **Current Turn Memory**: Current user message and immediate request state.
2. **Working Memory**: Recent messages (`working_memory_window=8`), `active_agent`, and `conversation_state` persisted in `conversations` and `messages`.
3. **Episodic Memory**: Compact conversation summaries (`episodic_memories`) with topics, entities, 384-d `BAAI/bge-small-en-v1.5` embeddings, and consent metadata.
4. **Semantic Memory**: Persistent personal knowledge and procedural preferences (`semantic_memories`) extracted from explicit user statements, distinguishing `explicit_user_statement` from interpretations.
5. **Profile / Explicit Preference Memory**: User-editable key-value preferences (`user_preferences`).

## Selective Retrieval Scoring
Memory retrieval is skipped for simple greetings/acknowledgements. When needed:
`Memory Score = 0.55 * Semantic Similarity + 0.25 * Keyword Relevance + 0.20 * Recency Score`

Every retrieval attempt (and whether retrieved memories were included in the LLM prompt) is logged in `memory_retrieval_logs` and displayed in the chat UI and Memory Explorer.
