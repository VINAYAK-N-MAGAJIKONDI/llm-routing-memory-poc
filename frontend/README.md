# Frontend: Multi-Agent LLM Routing & Memory Explorer

The frontend is a modern web application built with **Next.js 16 (App Router)**, **Tailwind CSS**, and **Lucide React**. It provides real-time interaction with the multi-agent routing system, memory inspection, and clinician discovery.

---

## 🖥️ User Interface Workspaces

1. **Chat Workspace (`components/ChatWorkspace.tsx`)**:
   - Interactive conversation interface with real-time model routing indicators.
   - Shows active model, response latency, and token consumption per message.
   - Automatically surfaces clinician recommendations when distress or matching intent is triggered.

2. **Multi-Tier Memory Explorer (`components/MemoryExplorer.tsx`)**:
   - **Working Memory:** View live conversation context and session state.
   - **Episodic Memory:** Browse conversation summaries and temporal topics.
   - **Semantic Memory:** Inspect extracted personal facts, insights, and vector similarity scores.
   - **User Preferences:** Configure preferred language, therapeutic approach, budget, and modality.
   - **Retrieval Logs:** Audit every semantic search query, latency, and hit count.

3. **Observability Dashboard (`components/ObservabilityDashboard.tsx`)**:
   - Real-time performance analytics including p50/p95 latency metrics, model routing breakdown, and token usage statistics.

4. **Therapist Match Directory (`components/TherapistDiscovery.tsx`)**:
   - Search and filter candidate clinician profiles by approach, language, modality, and budget.
   - Review match rationale and compatibility breakdowns.

---

## 🛠️ Local Development

### Installation & Run

```bash
# Install dependencies
npm install

# Start development server
npm run dev -- -p 3000
```

Open [http://localhost:3000](http://localhost:3000) to view the application.

### Production Build

```bash
# Create optimized production build
npm run build

# Start production server locally
npm run start
```
