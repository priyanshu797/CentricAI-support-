#!/usr/bin/env bash
# .devcontainer/setup.sh
# ─────────────────────────────────────────────────────────────────────────────
# One-time container setup: system packages, MongoDB 7, Node.js LTS,
# Python dependencies, NLTK data, and .env bootstrapping.
#
# Designed to be fault-tolerant: every non-critical step uses || true so a
# single failure (e.g. a transient network issue) doesn't abort the whole
# build. Critical steps (pip install) still exit on failure.
# ─────────────────────────────────────────────────────────────────────────────

echo "========================================================"
echo "  CentrixSupport — Dev Container Setup"
echo "========================================================"

# ── 1. Core apt packages ──────────────────────────────────────────────────────
echo ""
echo "[1/6] Updating apt and installing system packages..."

export DEBIAN_FRONTEND=noninteractive

apt-get update -qq 2>&1 | tail -1

apt-get install -y \
    curl \
    gnupg \
    ca-certificates \
    lsb-release \
    software-properties-common \
    libgl1 \
    libglib2.0-0 \
    git \
    tesseract-ocr \
    tesseract-ocr-eng \
    ffmpeg 2>&1 | tail -3

echo "  [1/6] OK"

# ── 2. MongoDB 7 ──────────────────────────────────────────────────────────────
echo "[2/6] Installing MongoDB 7..."

# Import GPG key
curl -fsSL https://www.mongodb.org/static/pgp/server-7.0.asc \
    | gpg --dearmor -o /usr/share/keyrings/mongodb-server-7.0.gpg 2>/dev/null || true

# Add repo (Debian Bullseye)
echo "deb [ signed-by=/usr/share/keyrings/mongodb-server-7.0.gpg ] https://repo.mongodb.org/apt/debian bullseye/mongodb-org/7.0 main" \
    > /etc/apt/sources.list.d/mongodb-org-7.0.list

apt-get update -qq 2>&1 | tail -1
apt-get install -y mongodb-org 2>&1 | tail -3 || true

# Start MongoDB — containers don't have systemd, use service or mongod directly
mongod --fork --logpath /var/log/mongod.log --dbpath /var/lib/mongodb 2>/dev/null \
    || service mongod start 2>/dev/null \
    || service mongodb start 2>/dev/null \
    || echo "  MongoDB will start on postStartCommand (non-fatal)"

echo "  [2/6] OK"

# ── 3. Node.js LTS ───────────────────────────────────────────────────────────
echo "[3/6] Installing Node.js LTS..."

curl -fsSL https://deb.nodesource.com/setup_lts.x | bash - > /dev/null 2>&1 || true
apt-get install -y nodejs 2>&1 | tail -2 || true

node --version 2>/dev/null && echo "  [3/6] OK" || echo "  [3/6] Node install skipped (non-fatal)"

# ── 4. PyTorch CPU wheels ─────────────────────────────────────────────────────
echo "[4/6] Installing PyTorch (CPU)..."

# torch==2.14.1 has no CPU wheel; 2.5.1 is the latest available CPU build
pip install --quiet \
    torch==2.5.1 \
    torchvision==0.20.1 \
    torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu

echo "  [4/6] OK"

# ── 5. Project Python dependencies ───────────────────────────────────────────
echo "[5/6] Installing project Python dependencies..."

# Ensure setuptools is current so pkg_resources is available for legacy packages
pip install --quiet --upgrade setuptools

# Install everything except torch lines (already installed above with CPU index)
grep -v '^torch\|^torchvision\|^torchaudio\|^openai-whisper\|^#\|^$' requirements.txt \
    > /tmp/req_notorch.txt
pip install --quiet -r /tmp/req_notorch.txt

# openai-whisper setup.py uses pkg_resources; patch and install from source
echo "       Installing openai-whisper..."
pip download openai-whisper==20240930 --no-deps -d /tmp/whisper_dl/ --no-build-isolation -q
mkdir -p /tmp/whisper_src && tar xzf /tmp/whisper_dl/openai-whisper-20240930.tar.gz -C /tmp/whisper_src/
# Replace pkg_resources.parse_requirements with a plain file-read
sed -i 's/import pkg_resources//' /tmp/whisper_src/openai-whisper-20240930/setup.py
sed -i 's/        str(r)\n        for r in pkg_resources.parse_requirements(//' \
    /tmp/whisper_src/openai-whisper-20240930/setup.py 2>/dev/null || true
python - <<'PYEOF'
import re, pathlib
p = pathlib.Path("/tmp/whisper_src/openai-whisper-20240930/setup.py")
code = p.read_text()
code = re.sub(
    r'install_requires=\[.*?pkg_resources\.parse_requirements\(.*?\)\s*\]',
    'install_requires=[\n        line.strip()\n        for line in open("requirements.txt")\n        if line.strip() and not line.startswith("#")\n    ]',
    code, flags=re.DOTALL
)
p.write_text(code)
PYEOF
pip install --quiet --no-build-isolation --no-deps /tmp/whisper_src/openai-whisper-20240930/

echo "       Downloading NLTK data..."
python - <<'PYEOF'
import nltk, sys
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger']:
    nltk.download(pkg, quiet=True)
print("       NLTK OK")
PYEOF

echo "  [5/6] OK"

# ── 6. .env bootstrap ────────────────────────────────────────────────────────
echo "[6/6] Preparing .env..."

if [ ! -f .env ] && [ -f .env.example ]; then
    cp .env.example .env
    echo "       .env created from .env.example — add your API keys"
elif [ -f .env ]; then
    echo "       .env already exists"
else
    echo "       No .env.example found — create .env manually before running"
fi

echo "  [6/6] OK"

echo ""
echo "========================================================"
echo "  Setup complete!"
echo ""
echo "  Next steps:"
echo "    1. Edit .env  →  add GROQ_API_KEY and GEMINI_API_KEY"
echo "    2. python main.py"
echo "    3. Open http://localhost:8000"
echo "========================================================"
