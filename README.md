# CentrixSupport — Advanced AI Wellness Support Platform

CentrixSupport is an **empathetic AI wellness companion** built with a full agentic RAG pipeline. It answers mental-health and wellbeing questions, works with uploaded documents, searches the web for live information, tracks mood and tasks, generates self-care plans, and transcribes audio — all through a streaming chat interface with a live execution timeline.

---

## Table of Contents

1. [Features](#features)
2. [Tech Stack](#tech-stack)
3. [Project Structure](#project-structure)
4. [Quick Start (Local)](#quick-start-local)
5. [Dev Container (Docker)](#dev-container-docker)
6. [Environment Variables](#environment-variables)
7. [How the RAG Pipeline Works](#how-the-rag-pipeline-works)
8. [Agent & Tools](#agent--tools)
9. [MCP Servers](#mcp-servers)
10. [ML Intent Classifier](#ml-intent-classifier)
11. [Observability (Langfuse)](#observability-langfuse)
12. [API Endpoints](#api-endpoints)
13. [Frontend](#frontend)
14. [Running Tests](#running-tests)
15. [Scripts & Notebooks](#scripts--notebooks)
16. [Deployment](#deployment)

---

## Features

| Feature | Description |
|---|---|
| **Streaming chat** | Real-time token-by-token response with live execution timeline (Analyzing → Thinking → Searching → Generating) |
| **Document RAG** | Upload PDF, DOCX, TXT, images and ask questions grounded in your documents |
| **Web search** | Live web answers via SerpApi (Google) or DuckDuckGo fallback |
| **Emotion detection** | Keyword-weighted emotion classifier per message with intensity scoring |
| **Mood tracking** | Log moods, view history, get daily mind-check summaries |
| **Task management** | Create, list and complete tasks via chat |
| **Self-care plans** | LLM-generated personalised 7-day wellness plans |
| **Breathing exercises** | LLM-guided breathing exercise instructions |
| **Audio transcription** | Whisper-based audio-to-text for voice input |
| **Semantic cache** | Paraphrase-aware cosine similarity cache (MiniLM embeddings, threshold 0.88) |
| **Groundedness check** | LLM-as-judge verifier — every document answer is scored for claim support |
| **Retrieval quality** | Precision & recall LLM-as-judge scores pushed to Langfuse per query |
| **RAG dashboard** | SQLite-backed metrics dashboard at `/dashboard` |
| **Multilingual** | English + Hindi (Hinglish) detection and responses |
| **Crisis detection** | High-risk message detection with priority support response |
| **Neumorphic UI** | Dark-teal neumorphic input, pulse-ring loader, mask-rise text animation |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Web framework** | Flask 3.0 + Flask-CORS + Gunicorn |
| **Primary LLM** | Groq (`openai/gpt-oss-120b`) |
| **Fallback LLM** | Google Gemini (`gemini-2.0-flash`) via OpenAI-compatible endpoint |
| **RAG / Embeddings** | LlamaIndex 0.11 + `sentence-transformers/all-MiniLM-L6-v2` |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Vector store** | FAISS (CPU) |
| **ML classifier** | TF-IDF + LogisticRegression (scikit-learn) — CLINC150-OOS intent dataset |
| **Document parsing** | pdfplumber, python-docx, pytesseract (OCR), OpenCV, Whisper |
| **Database** | MongoDB (conversations, mood, tasks) + SQLite (RAG metrics) |
| **Observability** | Langfuse v2 (traces, spans, scores, groundedness, precision, recall) |
| **Tool protocol** | MCP (Model Context Protocol) — in-process servers |
| **Web search** | SerpApi + DuckDuckGo fallback |
| **Frontend** | Vanilla JS (SSE streaming) + Tailwind CSS |
| **Python** | 3.10 |

---

## Project Structure

```
Advanced_Centrix_Support/
│
├── main.py                        # Flask app — all routes, startup, SSE streaming
├── prompt.py                      # System prompt definitions
├── requirements.txt               # All Python dependencies
├── .env.example                   # Template — copy to .env and fill in keys
│
├── app/
│   ├── agent_runner.py            # LLM-driven tool-calling agent (stream())
│   ├── agent_tools.py             # 9 callable tool wrappers (search, mood, tasks…)
│   ├── content_retrieval.py       # Full RAG pipeline: embed→retrieve→rerank→answer
│   ├── indexing_service.py        # Background document indexing (hash-deduplicated)
│   ├── llm_fallback.py            # Groq → Gemini automatic fallback
│   ├── observability.py           # Langfuse v2 wrapper (traces, spans, scores)
│   ├── rag_metrics.py             # SQLite RagMetrics store + MetricsStore
│   ├── error.py                   # AppError, ErrorCode, flask_error_response
│   ├── request_analysis.py        # Lightweight request intent analysis
│   ├── request_context.py         # TrustedContext, session/document helpers
│   ├── mood_store.py              # MoodStore + MoodEntry (MongoDB)
│   ├── mongo_store.py             # Conversation persistence (MongoDB)
│   ├── task_manager.py            # TaskStore (MongoDB)
│   ├── self_care_plan.py          # 7-day plan generator
│   ├── mental_exercises.py        # Breathing exercise generator
│   ├── web_search.py              # SerpApi + DuckDuckGo adapter
│   │
│   ├── ml/
│   │   ├── query_router.py        # Trained model inference wrapper
│   │   └── router.joblib          # Trained TF-IDF + LogReg bundle (gitignored)
│   │
│   └── mcp/
│       ├── client.py              # MCPClient — discovers + calls in-process servers
│       ├── knowledge_server.py    # MCP server: search_knowledge, summarize_document
│       ├── data_server.py         # MCP server: mood, tasks, self-care, breathing
│       ├── context.py             # TrustedContext propagation
│       └── protocol.py            # MCPToolSchema, MCPToolResult types
│
├── scripts/
│   ├── train_intent_classifier.py # CLI training script (reads Data/, writes router.joblib)
│   └── evaluate_intent_classifier.py # Route-accuracy evaluator on test set
│
├── notebooks/
│   └── train_intent_classifier.ipynb # Step-by-step training notebook (25 cells)
│
├── Data/
│   ├── data_full.json             # CLINC150-OOS dataset (15k train, 4.5k test, 1k OOS)
│   └── domains.json               # 150 intents → 10 domain groups
│
├── templates/                     # Jinja2 HTML templates
│   ├── index.html                 # Main chat page
│   ├── home.html                  # Landing page
│   ├── dashboard.html             # RAG metrics dashboard
│   └── ...                        # about, help, contact, resource, disclaimer
│
├── static/
│   ├── css/style8.css             # Main stylesheet (neumorphic theme)
│   └── js/script8.js              # Chat SSE consumer, streaming bubble, timeline
│
├── .devcontainer/
│   ├── devcontainer.json          # Dev Container config (Python 3.10, MongoDB 7, Node LTS)
│   ├── setup.sh                   # One-time container setup script
│   └── README.md                  # Dev container usage guide
│
├── tests/
│   ├── test_llm_fallback.py       # LLM fallback unit tests
│   └── test_agent_runner.py       # Agent synthesis unit tests
│
└── uploads/                       # Uploaded files (gitignored)
    storage/                       # RAG vector indexes (gitignored)
    rag_metrics.db                 # SQLite metrics DB (gitignored)
```

---

## Quick Start (Local)

### Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python | 3.10 | https://python.org |
| Tesseract OCR | any | `winget install UB-Mannheim.TesseractOCR` |
| FFmpeg | any | `winget install Gyan.FFmpeg` |
| MongoDB | 7.x (optional) | https://www.mongodb.com/try/download/community |

### 1. Clone & create a virtual environment

```bash
git clone <repo-url>
cd Advanced_Centrix_Support

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
# Install PyTorch CPU wheels first (must come from PyTorch index)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Install the rest
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Open .env and fill in at minimum:
#   FLASK_SECRET_KEY   (generate with: python -c "import secrets; print(secrets.token_hex(32))")
#   GROQ_API_KEY       (get from https://console.groq.com/keys)
#   GEMINI_API_KEY     (get from https://aistudio.google.com/apikey)
```

### 4. Run the app

```bash
python main.py
```

Open **http://localhost:8000**

---

## Dev Container (Docker)

The Dev Container gives you a fully configured Ubuntu environment with Python 3.10, Tesseract, FFmpeg, MongoDB 7, Node.js LTS, and all pip dependencies — without installing anything on your machine.

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [VS Code](https://code.visualstudio.com/) or [Kiro IDE](https://kiro.dev/)
- Dev Containers extension (`ms-vscode-remote.remote-containers`)

### Starting the Dev Container

1. Open the project folder in VS Code / Kiro
2. Press `Ctrl+Shift+P` → **"Dev Containers: Reopen in Container"**
3. Wait for the first build (~5–10 min; subsequent opens are ~10 s)

### Setting API Keys inside the container

The container pre-sets safe non-secret defaults (MongoDB URI, ports, model names). You still need to add your secret API keys.

**Option A — `.env` file (recommended):**
```bash
# Inside the container terminal
cp .env.example .env
# Edit .env and fill in your keys
nano .env
```

**Option B — VS Code workspace settings:**
Add to `.vscode/settings.json` (not committed):
```json
{
  "terminal.integrated.env.linux": {
    "GROQ_API_KEY": "your-key-here",
    "GEMINI_API_KEY": "your-key-here"
  }
}
```

**Option C — Docker environment file:**
Create a `docker.env` file in the project root (gitignored):
```
GROQ_API_KEY=your-key-here
GEMINI_API_KEY=your-key-here
```
Then reference it in `.devcontainer/devcontainer.json` under `runArgs`:
```json
"runArgs": ["--env-file", "docker.env"]
```

### Running the app inside the container

```bash
# The container terminal opens at /workspaces/Advanced_Centrix_Support
python main.py
# → App available at http://localhost:8000 (port is forwarded automatically)
```

### Rebuilding the container

```bash
# After changing devcontainer.json or setup.sh:
Ctrl+Shift+P → "Dev Containers: Rebuild Container Without Cache"
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `FLASK_SECRET_KEY` | ✅ | — | Flask session signing key. Generate: `secrets.token_hex(32)` |
| `GROQ_API_KEY` | ✅ | — | Groq API key (primary LLM). Get at [console.groq.com](https://console.groq.com/keys) |
| `GEMINI_API_KEY` | ✅ | — | Google Gemini API key (fallback LLM). Get at [aistudio.google.com](https://aistudio.google.com/apikey) |
| `GEMINI_BASE_URL` | — | Google OpenAI-compat URL | Gemini OpenAI-compatible endpoint |
| `GEMINI_MODEL` | — | `gemini-2.0-flash` | Fallback model name |
| `SERPAPI_API_KEY` | — | — | SerpApi key for Google Search. Leave empty → DuckDuckGo |
| `MONGO_URI` | — | — | MongoDB connection string. Leave empty → no persistence |
| `MONGO_DB` | — | `centrix_support` | MongoDB database name |
| `LANGFUSE_SECRET_KEY` | — | — | Langfuse secret key for observability |
| `LANGFUSE_PUBLIC_KEY` | — | — | Langfuse public key |
| `LANGFUSE_HOST` | — | `https://cloud.langfuse.com` | Langfuse server URL |
| `LANGFUSE_ENABLED` | — | `true` | Set `false` to disable all tracing |
| `HOST` | — | `0.0.0.0` | Flask bind address |
| `PORT` | — | `8000` | Flask port |
| `MCP_HEALTH_TOKEN` | — | — | Bearer token to protect `GET /health/mcp`. Leave empty to disable |
| `CACHE_SIMILARITY_THRESHOLD` | — | `0.88` | Semantic cache cosine threshold (0–1). Lower = more cache hits |
| `GROQ_MODEL` | — | `openai/gpt-oss-120b` | Override primary Groq model |
| `SENDER_EMAIL` | — | — | SMTP sender for the contact form |
| `SENDER_PASSWORD` | — | — | SMTP password |
| `RECEIVER_EMAIL` | — | — | Contact form recipient email |

---

## How the RAG Pipeline Works

```
User question
      │
      ▼
┌─────────────────────────────────────┐
│  QueryClassifier.classify()         │  ← ML intent classifier (trained model)
│  Intent: conversational / web /     │
│          factual / calculator / oos │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│  Semantic Cache lookup              │  ← cosine similarity ≥ 0.88 = cache hit
│  (MiniLM embeddings, L1+L2 cache)   │
└─────────────────────────────────────┘
      │ miss
      ▼
┌─────────────────────────────────────┐
│  Route by intent                    │
│  conversational → greeting          │
│  calculator     → math eval         │
│  web_search     → DuckDuckGo/Google │
│  oos            → graceful fallback │
│  factual        ↓                   │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│  Document retrieval (if index)      │
│  1. Embed query (all-MiniLM-L6-v2)  │
│  2. Vector search K=20 (FAISS)      │
│  3. Cross-encoder rerank → K=5      │
│  4. Score ≥ DOC_RELEVANCE_THRESHOLD │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│  LLM answer generation (Groq)       │
│  + Groundedness check (LLM-judge)   │
│  + Precision/Recall (LLM-judge)     │
│  + Langfuse spans + scores          │
└─────────────────────────────────────┘
      │
      ▼
   Response + sources
```

**Document upload & indexing:**
1. Upload via `/upload` (max 25 MB, SHA-256 deduplicated)
2. `DocumentIndexingService` runs in background: extract text → clean → chunk (512 tokens, 50 overlap) → embed → persist FAISS index
3. Status polled at `/documents/<id>/status`

---

## Agent & Tools

`AgentRunner.stream()` runs a tool-calling loop (up to 8 iterations):

1. Build messages (system prompt + 6-turn history + user question)
2. Call Groq with tool schemas (`tool_choice="auto"`)
3. Execute tool calls → inject results → repeat
4. Stream synthesis response (Groq first, Gemini fallback)

**Live execution timeline** events are yielded as `StreamEvent` markers and shown in the UI one at a time:

| Stage | Trigger |
|---|---|
| Analyzing | Request analysis starts |
| Thinking | Agent planning loop starts |
| Searching the web | `search_web` tool called |
| Reading sources | `search_knowledge` / doc tool called |
| Evaluating information | All tools done, synthesis starting |
| Generating response | LLM streaming begins |

### Available Tools (9 total)

| Tool | What it does |
|---|---|
| `analyze_emotion` | Detects emotion in text, logs to MongoDB |
| `search_knowledge` | RAG search over uploaded documents |
| `search_uploaded_document` | Direct document Q&A |
| `summarize_document` | Summarize an uploaded file |
| `search_web` | Web search (SerpApi / DuckDuckGo) |
| `create_self_care_plan` | LLM-generated 7-day wellness plan |
| `start_breathing_exercise` | Guided breathing exercise text |
| `get_tasks` / `create_task` | Task management via MongoDB |
| `log_mood` / `get_mood_history` | Mood tracking via MongoDB |

---

## MCP Servers

The agent calls tools through two in-process MCP (Model Context Protocol) servers:

| Server | Tools |
|---|---|
| `centrix_knowledge_mcp` | `search_knowledge`, `search_uploaded_document`, `summarize_document` |
| `centrix_data_mcp` | `get_tasks`, `create_task`, `get_mood_history`, `log_mood`, `create_self_care_plan`, `start_breathing_exercise` |

The `MCPClient` auto-discovers both servers at startup, validates tool schemas with `jsonschema`, and enforces `TrustedContext` (session, document, user) on every call.

---

## ML Intent Classifier

Replaces the old keyword-based `QueryClassifier` with a trained TF-IDF + Logistic Regression model on the **CLINC150-OOS** benchmark dataset.

### Results

| Metric | Value |
|---|---|
| In-scope test accuracy | **92.6%** |
| RAG route accuracy (in-scope) | **96.0%** |
| OOS precision | 84.5% |
| OOS recall | 58.4% |
| OOS F1 | 0.69 |

### Route mapping

| CLINC150 domain | RAG route |
|---|---|
| `small_talk`, `meta` | `conversational` |
| `weather`, `traffic`, `flight_status` | `web_search` |
| All other domains | `factual` (→ RAG retrieval) |
| Low-confidence (< threshold) | `oos` (graceful fallback) |
| Math expression (regex) | `calculator` |

### Training

```bash
# CLI (fastest)
python scripts/train_intent_classifier.py
# → saves app/ml/router.joblib

# Or open the step-by-step notebook
jupyter lab notebooks/train_intent_classifier.ipynb
```

### Evaluating route accuracy

```bash
python scripts/evaluate_intent_classifier.py
# Prints per-route precision/recall/F1, confusion matrix, and sample misroutes
```

---

## Observability (Langfuse)

Every request is traced in Langfuse with the following spans and scores:

| Span / Score | What it captures |
|---|---|
| `agent-stream` trace | Full request lifecycle |
| `llm-call` generation span | LLM input/output, token counts, latency, provider |
| `retrieval-quality` span | Precision + recall (LLM-judged) |
| `groundedness-check` span | Supported/unsupported claims, verdict |
| `provider-fallback` span | Groq→Gemini fallback event |
| `retrieval_top_similarity` score | Top cosine similarity of retrieved chunks |
| `retrieval_precision` score | LLM-judged fraction of relevant chunks |
| `retrieval_recall` score | LLM-judged context sufficiency |
| `groundedness` score | Fraction of answer claims supported by context |

**Enable:**
```env
LANGFUSE_ENABLED=true
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
```

**Local dashboard:** Also available at `/dashboard` — SQLite-backed metrics for every query (latency, tokens, groundedness, retrieval scores, cache hits).

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Landing page |
| `GET` | `/index` | Main chat page |
| `GET` | `/about` | About page |
| `GET` | `/help` | Help page |
| `GET` | `/resource` | Resources page |
| `GET` | `/contact` | Contact page |
| `GET` | `/disclaimer` | Disclaimer page |
| `GET` | `/learn_more` | Learn more page |
| `POST` | `/upload` | Upload files for RAG (max 25 MB). Returns `document_id` |
| `GET` | `/documents/<id>/status` | Polling endpoint for indexing progress |
| `POST` | `/search` | Non-streaming chat (returns full response as JSON) |
| `GET` | `/search/stream` | **SSE streaming chat** — main endpoint. Params: `q`, `session_name`, `document_id` |
| `POST` | `/emotion/analyze` | Analyze emotion in arbitrary text |
| `POST` | `/conversation/history` | Load conversation history for a session |
| `POST` | `/conversation/clear` | Clear conversation history |
| `POST` | `/send_email` | Send contact form email |
| `GET` | `/api/tasks` | List tasks for a session |
| `POST` | `/api/tasks` | Create a task |
| `POST` | `/api/tasks/<id>/complete` | Mark task complete |
| `GET` | `/api/mood` | Get mood history |
| `POST` | `/api/mood` | Log a mood entry |
| `GET` | `/dashboard` | RAG metrics dashboard (HTML) |
| `GET` | `/dashboard/api/metrics` | Metrics JSON (paginated) |
| `POST` | `/dashboard/api/clear` | Clear all metrics records |
| `GET` | `/health` | Health check JSON |
| `GET` | `/health/mcp` | MCP server health (requires `MCP_HEALTH_TOKEN`) |
| `GET` | `/uploads/<filename>` | Serve uploaded file (session-gated) |

### SSE frame types (`/search/stream`)

```json
{ "type": "meta",     "emotion_detected": "stressed", "tool_used": "docs" }
{ "type": "status",   "stage": "thinking", "label": "Thinking" }
{ "type": "ping" }
{ "type": "chunk",    "text": "Here is what I found..." }
{ "type": "done",     "sources": ["file.pdf"] }
{ "type": "insights", "data": { ... } }
{ "type": "error",    "message": "..." }
```

---

## Frontend

The main chat page (`templates/index.html` + `static/js/script8.js` + `static/css/style8.css`) features:

- **Streaming chat** with SSE — responses stream token by token
- **Live AI Execution Timeline** — single active stage shown below pulse-ring loader
- **Pulse-ring loading animation** — replaces the 3-dot loader while AI thinks
- **Mask-rise text animation** — rendered markdown rises through a clip mask on finalize
- **Neumorphic dark-teal input** — inset shadow styled to match the theme
- **Document upload bar** — progress ring, SHA-256 dedup, 25 MB limit
- **Emotion pill** — coloured pill appended to bot messages when emotion detected
- **Response insights** — "View Insights" button opens a telemetry modal
- **Voice input** — mic button (SpeechRecognition API)
- **Copy & read-aloud** — per-message action buttons
- **RAG dashboard** — `/dashboard` for query metrics and groundedness scores

---

## Running Tests

```bash
python -m unittest tests.test_llm_fallback tests.test_agent_runner -v
```

---

## Scripts & Notebooks

| File | What it does |
|---|---|
| `scripts/train_intent_classifier.py` | Trains TF-IDF + LogReg on CLINC150-OOS, saves `app/ml/router.joblib` |
| `scripts/evaluate_intent_classifier.py` | Measures route-level RAG accuracy (not just intent accuracy) on the test set |
| `notebooks/train_intent_classifier.ipynb` | 25-cell interactive training walkthrough (same logic as the CLI script, easier to follow) |

---

## Deployment

### Local development server

```bash
python main.py
```

### Production (Gunicorn)

```bash
gunicorn -w 2 -b 0.0.0.0:8000 --timeout 120 "main:app"
```

> Use `-w 2` or `-w 4` depending on CPU cores. The RAG pipeline and embedding model are loaded once per worker, so more workers = more RAM.

### Environment tips for production

```env
FLASK_ENV=production
FLASK_DEBUG=0
LANGFUSE_ENABLED=true       # enable full observability
MONGO_URI=mongodb+srv://...  # use MongoDB Atlas
SERPAPI_API_KEY=...          # enable Google Search (DuckDuckGo is rate-limited)
```

### File storage

The following directories are created automatically and must be writable:

```
uploads/        # uploaded files
storage/        # RAG vector indexes (FAISS + LlamaIndex metadata)
rag_cache/      # embedding cache
app/cache/      # semantic response cache (L1 memory + L2 pickle)
app/ml/         # trained model artifact (router.joblib)
```

For multi-instance deployments, mount these as shared volumes or use an object store.

---

## Contributing

1. Fork → create a feature branch
2. Run tests: `python -m unittest tests.test_llm_fallback tests.test_agent_runner -v`
3. Lint: `ruff check app/ main.py`
4. Type-check: `mypy app/ main.py --ignore-missing-imports`
5. Open a PR

---

*Built with Flask · Groq · Gemini · LlamaIndex · sentence-transformers · scikit-learn · Langfuse · MCP*
