# Explainable Psychologist Recommendation Engine

> **Disclaimer:** All seeded therapist profiles are **fictional demonstration data** (`is_fictional_demo=true`, `verification_status="fictional_demo_unverified"`). Compatibility scores are internal engineering ranking signals, not clinical predictions or probabilities of treatment success.

## Pipeline
1. **Hard Eligibility Filtering**: Validates credentials, verification flag (when requested), language, budget (`fee <= max_budget`), session modality, and availability.
2. **Semantic + Feature Scoring**: Computes cosine similarity between user concerns and therapist profile embeddings (`BAAI/bge-small-en-v1.5`), plus normalized [0, 1] feature scores.
3. **Deterministic Weighted Ranking**:
   - Expertise compatibility: 30%
   - Therapeutic approach compatibility: 20%
   - Language compatibility: 15%
   - Availability: 15%
   - Budget & modality compatibility: 10%
   - Reliable feedback signal (Bayesian-smoothed): 10%
4. **Explainable Top-5 Output**: Returns compatibility breakdown, matched attributes, natural-language explanation, and explicit gaps/mismatches.
