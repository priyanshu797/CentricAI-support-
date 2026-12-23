# Dev Container — CentrixSupport

Opens the project inside a fully-configured Ubuntu (Debian Bullseye) container
with Python 3.10, Tesseract OCR, FFmpeg, MongoDB 7, Node.js LTS, and all pip
dependencies pre-installed.

## Prerequisites

| Tool | Install |
|------|---------|
| Docker Desktop | https://www.docker.com/products/docker-desktop/ |
| VS Code | https://code.visualstudio.com/ |
| Dev Containers extension | `ms-vscode-remote.remote-containers` |

## Quick start

```bash
# 1. Clone / open the project in VS Code
code .

# 2. VS Code will prompt "Reopen in Container" — click it.
#    Or: Ctrl+Shift+P → "Dev Containers: Reopen in Container"

# 3. Wait for the first build (~5–10 min; subsequent opens are ~10 s).

# 4. Copy the env template and fill in your API keys
cp .env.example .env
# Edit .env — add GROQ_API_KEY, GEMINI_API_KEY, etc.

# 5. Run the app
python main.py
# → Open http://localhost:8000
```

## What the container includes

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.10 | Runtime (matches production) |
| Ubuntu | Debian Bullseye | Base OS |
| Tesseract OCR | latest apt | Image/PDF text extraction (`pytesseract`) |
| FFmpeg | latest apt | Audio transcription (`openai-whisper`) |
| MongoDB | 7.x | Conversation, mood & task persistence |
| Node.js | LTS | JS syntax checking (`node --check`) |
| All pip deps | see `requirements.txt` | Full project stack |

## Environment variables

Non-secret defaults are pre-set in `devcontainer.json → remoteEnv` so the app
starts without a `.env` file. Secret keys are listed as empty strings — you
**must** supply them in a real `.env` file.

| Variable | Default in container | Notes |
|----------|---------------------|-------|
| `FLASK_ENV` | `development` | Enables debug reloader |
| `FLASK_DEBUG` | `1` | Hot reload on save |
| `HOST` | `0.0.0.0` | Bind all interfaces |
| `PORT` | `8000` | Forwarded to host |
| `MONGO_URI` | `mongodb://localhost:27017` | Container-local MongoDB |
| `MONGO_DB` | `centrix_support` | Database name |
| `LANGFUSE_ENABLED` | `false` | Tracing off in dev |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Fallback LLM |
| `CACHE_SIMILARITY_THRESHOLD` | `0.88` | Semantic cache sensitivity |

## VS Code extensions (auto-installed)

- **ms-python.python** + **vscode-pylance** + **debugpy** — Python IntelliSense & debugging
- **charliermarsh.ruff** — Linter & formatter (project uses ruff)
- **ms-python.mypy-type-stubs** — Type checking (mypy.ini present)
- **ms-toolsai.jupyter** — Notebook support (`notebooks/` training files)
- **mongodb.mongodb-vscode** — MongoDB Playground & connection explorer
- **eamodio.gitlens** — Git history & blame
- **esbenp.prettier-vscode** — JS / HTML / CSS formatting
- **ms-azuretools.vscode-docker** — Docker view

## Volume mounts

Two named Docker volumes are mounted for caching to speed up rebuilds:

| Volume | Mount path | Contents |
|--------|-----------|----------|
| `centrixsupport-pip-cache` | `/root/.cache/pip` | pip wheel cache |
| `centrixsupport-hf-cache` | `/root/.cache/huggingface` | HuggingFace model cache |

These persist across container rebuilds so you don't re-download large models
(sentence-transformers, Whisper) every time.

## Rebuilding the container

```bash
# Full rebuild (after changing devcontainer.json or setup.sh):
Ctrl+Shift+P → "Dev Containers: Rebuild Container"

# Rebuild without cache (slowest but cleanest):
Ctrl+Shift+P → "Dev Containers: Rebuild Container Without Cache"
```

## Running tests

```bash
python -m unittest tests.test_llm_fallback tests.test_agent_runner -v
```

## Training the intent classifier

```bash
# CLI
python scripts/train_intent_classifier.py

# Or open the notebook
jupyter lab notebooks/train_intent_classifier.ipynb
```
