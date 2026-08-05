#!/bin/bash
# HemaGuide Launcher (Linux)
# Run with: ./HemaGuide.sh
# Equivalent of HemaGuide.command (macOS) / HemaGuide.bat (Windows).

set -e

# Change to the directory containing this script
cd "$(dirname "$0")"

echo ""
echo "  ╔══════════════════════════════════════╗"
echo "  ║         HemaGuide Launcher           ║"
echo "  ╚══════════════════════════════════════╝"
echo ""

# --- Open a URL in the browser if a display is available, otherwise just print it ---
# On headless/remote machines (SSH, no X/Wayland) there is nothing to open a
# browser on, so we print the URL instead of failing. Never let this abort
# the script (set -e), since the server must keep running either way.
open_url() {
    local url="$1"
    if [ -n "$DISPLAY" ] || [ -n "$WAYLAND_DISPLAY" ]; then
        if command -v xdg-open &> /dev/null; then
            xdg-open "$url" &> /dev/null &
            disown 2>/dev/null || true
            return 0
        fi
    fi
    echo "  No display detected — open this URL yourself:"
    echo "  $url"
    return 0
}

# --- Check Python 3.12+ ---
PYTHON_CMD=""
for CMD in python3.14 python3.13 python3.12 python3; do
    if command -v "$CMD" &> /dev/null && "$CMD" -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" 2>/dev/null; then
        PYTHON_CMD="$CMD"
        break
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    FOUND_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "none")
    echo "  [ERROR] HemaGuide requires Python 3.12 or newer (found: $FOUND_VERSION)."
    echo "  Install it via your package manager, e.g.:"
    echo "    sudo apt install python3.12 python3.12-venv"
    echo "  or from: https://www.python.org/downloads/"
    exit 1
fi

if ! "$PYTHON_CMD" -c "import venv" 2>/dev/null; then
    echo "  [ERROR] The 'venv' module is missing for $PYTHON_CMD."
    echo "  On Debian/Ubuntu install it with:"
    echo "    sudo apt install ${PYTHON_CMD}-venv"
    exit 1
fi

# --- Check Ollama ---
if ! command -v ollama &> /dev/null; then
    echo "  [ERROR] Ollama is not installed."
    echo ""
    echo "  Install it with:"
    echo "    curl -fsSL https://ollama.com/install.sh | sh"
    echo "  or see: https://ollama.com/download"
    exit 1
fi

# Start Ollama if not running
if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
    echo "  [INFO] Starting Ollama..."
    if command -v systemctl &> /dev/null && systemctl list-unit-files 2>/dev/null | grep -q '^ollama\.service'; then
        systemctl start ollama 2>/dev/null || (ollama serve &> /tmp/hemaguide-ollama.log & disown)
    else
        ollama serve &> /tmp/hemaguide-ollama.log &
        disown 2>/dev/null || true
    fi
    echo "  Waiting for Ollama to start..."
    TRIES=0
    while ! curl -s http://localhost:11434/api/tags &> /dev/null; do
        sleep 2
        TRIES=$((TRIES + 1))
        if [ $TRIES -ge 30 ]; then
            echo "  [ERROR] Ollama did not start within 60 seconds."
            echo "  Please start it manually ('ollama serve') and try again."
            exit 1
        fi
    done
    echo "  Ollama is ready."
fi

# --- Check Ollama models ---
DECISION_MODEL="gpt-oss:20b"
EMBEDDING_MODEL="embeddinggemma:300m"

for MODEL in "$DECISION_MODEL" "$EMBEDDING_MODEL"; do
    if ! ollama list 2>/dev/null | grep -q "$MODEL"; then
        echo "  [SETUP] Downloading model: $MODEL ..."
        if ! ollama pull "$MODEL"; then
            echo "  [ERROR] Failed to download $MODEL."
            echo "  Check your internet connection and try again."
            exit 1
        fi
    fi
done

# --- Setup Python venv (first run only) ---
# Recreate venv if it was built with an older Python version
if [ -d "venv" ] && ! venv/bin/python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" 2>/dev/null; then
    VENV_VERSION=$(venv/bin/python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "unknown")
    echo "  [SETUP] Existing venv uses Python $VENV_VERSION (< 3.12). Recreating with $PYTHON_CMD..."
    rm -rf venv
fi

if [ ! -d "venv" ]; then
    echo "  [SETUP] First run: creating Python environment with $PYTHON_CMD..."
    echo "  This may take 2-3 minutes."
    echo ""
    "$PYTHON_CMD" -m venv venv
    source venv/bin/activate
    pip install --upgrade pip -q
    echo "  Installing dependencies..."
    pip install -r requirements.txt -q
    echo "  Python environment ready."
    echo ""
else
    source venv/bin/activate
fi

# --- Check port 8000 ---
if curl -sf http://localhost:8000/api/health &> /dev/null; then
    echo "  [INFO] HemaGuide is already running!"
    echo "  Opening browser..."
    open_url "http://localhost:8000"
    exit 0
fi

# --- Start HemaGuide ---
echo "  [INFO] Starting HemaGuide server..."

# Store the backend PID so we can stop it later
python backend/main.py &
BACKEND_PID=$!

# Cleanup on exit
cleanup() {
    echo ""
    echo "  Stopping HemaGuide..."
    kill $BACKEND_PID 2>/dev/null
    wait $BACKEND_PID 2>/dev/null
    echo "  HemaGuide stopped."
}
trap cleanup EXIT INT TERM

# Wait for server to be ready
echo "  Waiting for server to start..."
TRIES=0
while ! curl -s http://localhost:8000/api/health &> /dev/null; do
    sleep 1
    TRIES=$((TRIES + 1))
    if [ $TRIES -ge 30 ]; then
        echo "  [ERROR] Server did not start within 30 seconds."
        echo "  Check the logs above for errors."
        exit 1
    fi
done

echo ""
echo "  ╔══════════════════════════════════════╗"
echo "  ║  HemaGuide is running!               ║"
echo "  ║  Browser opening...                  ║"
echo "  ║                                      ║"
echo "  ║  Close this window to stop.          ║"
echo "  ╚══════════════════════════════════════╝"
echo ""

# Open browser (or print the URL on headless machines)
open_url "http://localhost:8000"

# Keep running until terminal is closed / Ctrl+C
wait $BACKEND_PID
