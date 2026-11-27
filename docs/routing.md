# Three-Model Routing Design

## Agents & Provider Mapping
| Agent | Provider | Default Model | Responsibility |
| :--- | :--- | :--- | :--- |
| `lightweight_conversation` | Google Gemini | `gemini-3.5-flash-lite` | Greetings, acknowledgements, simple short queries |
| `deep_listening` | Groq Cloud | `openai/gpt-oss-20b` | Long personal narratives, emotional listening, structured extraction |
| `guided_reflection` | OpenRouter | `google/gemma-4-26b-a4b-it:free` | CBT-informed guided self-reflection, one question at a time |

## Routing Pipeline
1. **Crisis Safety Check**: Deterministic pattern matching intercepts urgent self-harm disclosures before any LLM call.
2. **Conversation State Continuation**: If `active_agent == "guided_reflection"` (or `in_guided_exercise == true`), short replies such as `"yes"` or `"okay"` stay on `guided_reflection` instead of falling back to the greeting model.
3. **Deterministic Greeting Rule**: Short greetings (`hi`, `hello`, `good morning`, `thanks`) route directly to `lightweight_conversation`.
4. **Feature-Based Intent Classifier**: Evaluates narrative length, sentence count, reflection keywords, and emotional narrative signals, producing a softmax-calibrated confidence score and explicit `RoutingDecision`.
5. **Fallback Policy**: If the primary provider errors or times out, `MindCareOrchestrator` tries the remaining configured providers and records `fallback_used=True`, `fallback_from_provider`, and `error_status` without ever pretending the failed model answered.
