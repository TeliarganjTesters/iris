#!/usr/bin/env bash
# Start all Iris services in separate terminal windows when possible.
# Usage: ./start_all.sh [--setup-only]

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv312"
VENV_ACTIVATE="$VENV_DIR/bin/activate"
VENV_PYTHON="$VENV_DIR/bin/python"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"
REQUIREMENTS_STAMP="$VENV_DIR/.requirements.sha256"
PYTHON_BIN=""

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
GRAY='\033[1;30m'
NC='\033[0m'

echo -e "${CYAN}Starting Iris services...${NC}"

SETUP_ONLY=0
if [ "${1:-}" = "--setup-only" ]; then
  SETUP_ONLY=1
fi

find_python312() {
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
    return 0
  fi

  if command -v pyenv >/dev/null 2>&1 && pyenv which python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(pyenv which python3.12)"
    return 0
  fi

  return 1
}

ensure_python312_venv() {
  if ! find_python312; then
    echo "Error: Python 3.12 was not found on this system."
    echo "Install Python 3.12, then re-run this script."
    exit 1
  fi

  if [ ! -x "$VENV_PYTHON" ]; then
    echo "Creating isolated Python 3.12 virtual environment at $VENV_DIR ..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi

  local detected_version
  detected_version="$($VENV_PYTHON -c 'import sys; print("%d.%d" % (sys.version_info.major, sys.version_info.minor))')"
  if [ "$detected_version" != "3.12" ]; then
    echo "Error: Existing venv at $VENV_DIR is Python $detected_version (expected 3.12)."
    echo "Remove $VENV_DIR and run again to recreate with Python 3.12."
    exit 1
  fi
}

detect_compute_profile() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo "gpu"
  else
    echo "cpu"
  fi
}

compute_requirements_hash() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$REQUIREMENTS_FILE" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$REQUIREMENTS_FILE" | awk '{print $1}'
  else
    echo ""
  fi
}

ensure_requirements() {
  if [ ! -f "$REQUIREMENTS_FILE" ]; then
    echo "No requirements.txt found, skipping dependency install."
    return 0
  fi

  local compute_profile
  local current_hash
  local saved_hash=""
  compute_profile="$(detect_compute_profile)"
  current_hash="$(compute_requirements_hash)"

  if [ -z "$current_hash" ]; then
    echo "Warning: Could not compute requirements hash (missing sha256 tool)."
    echo "Installing dependencies once for safety..."
    source "$VENV_ACTIVATE"
    python -m pip install --upgrade pip setuptools wheel
    if [ "$compute_profile" = "gpu" ]; then
      python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
      python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
    python -m pip install -r "$REQUIREMENTS_FILE"
    return $?
  fi

  current_hash="${current_hash}|${compute_profile}|py3.12"

  if [ -f "$REQUIREMENTS_STAMP" ]; then
    saved_hash="$(cat "$REQUIREMENTS_STAMP")"
  fi

  if [ "$current_hash" != "$saved_hash" ]; then
    echo "Environment change detected. Installing dependencies for profile '$compute_profile'..."
    source "$VENV_ACTIVATE"
    python -m pip install --upgrade pip setuptools wheel

    if [ "$compute_profile" = "gpu" ]; then
      python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
      python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi

    python -m pip install -r "$REQUIREMENTS_FILE"
    if [ $? -ne 0 ]; then
      echo "Dependency installation failed."
      return 1
    fi
    echo "$current_hash" >"$REQUIREMENTS_STAMP"
  else
    echo "Dependencies already up-to-date. Skipping install."
  fi
}

launch_in_terminal() {
  local title="$1"
  local command="$2"

  if command -v kitty >/dev/null 2>&1; then
    kitty --title "$title" bash -lc "$command; exec bash" >/dev/null 2>&1 &
  elif command -v x-terminal-emulator >/dev/null 2>&1; then
    x-terminal-emulator -T "$title" -e bash -lc "$command; exec bash" >/dev/null 2>&1 &
  elif command -v gnome-terminal >/dev/null 2>&1; then
    gnome-terminal --title="$title" -- bash -lc "$command; exec bash" >/dev/null 2>&1 &
  elif command -v konsole >/dev/null 2>&1; then
    konsole --new-tab --noclose -p tabtitle="$title" -e bash -lc "$command" >/dev/null 2>&1 &
  elif command -v xfce4-terminal >/dev/null 2>&1; then
    xfce4-terminal --title="$title" --hold -e "bash -lc '$command'" >/dev/null 2>&1 &
  elif command -v xterm >/dev/null 2>&1; then
    xterm -T "$title" -hold -e bash -lc "$command" >/dev/null 2>&1 &
  else
    return 1
  fi
}

run_background() {
  local name="$1"
  local command="$2"
  local log_file="$SCRIPT_DIR/${name}.log"

  nohup bash -lc "$command" >"$log_file" 2>&1 &
  echo "$!" >"$SCRIPT_DIR/${name}.pid"
}

ensure_python312_venv
ensure_requirements || exit 1

if [ "$SETUP_ONLY" -eq 1 ]; then
  echo -e "${CYAN}Setup complete. Python 3.12 environment is ready at ${VENV_DIR}.${NC}"
  exit 0
fi

CMD_FASTAPI="cd '$SCRIPT_DIR' && source '$VENV_ACTIVATE' && echo -e '${GREEN}FastAPI Server${NC}' && python -m uvicorn main:app --host 0.0.0.0 --reload"
CMD_WORKER="cd '$SCRIPT_DIR' && source '$VENV_ACTIVATE' && echo -e '${YELLOW}Celery Worker${NC}' && python -m celery -A celery_app worker --loglevel=info --pool=solo --concurrency=1"
CMD_FLOWER="cd '$SCRIPT_DIR' && source '$VENV_ACTIVATE' && echo -e '${MAGENTA}Flower Dashboard${NC}' && python -m celery -A celery_app flower --port=5555"

if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
  launch_in_terminal "Iris - FastAPI" "$CMD_FASTAPI" || true
  launch_in_terminal "Iris - Celery Worker" "$CMD_WORKER" || true
  launch_in_terminal "Iris - Flower" "$CMD_FLOWER" || true
fi

# If no GUI terminal worked, run in background and write logs/PIDs.
if ! pgrep -f "uvicorn main:app --reload" >/dev/null 2>&1; then
  run_background "fastapi" "$CMD_FASTAPI"
fi
if ! pgrep -f "celery -A celery_app worker" >/dev/null 2>&1; then
  run_background "celery_worker" "$CMD_WORKER"
fi
if ! pgrep -f "celery -A celery_app flower --port=5555" >/dev/null 2>&1; then
  run_background "flower" "$CMD_FLOWER"
fi

echo
echo -e "${CYAN}All services launched:${NC}"
echo -e "  ${GREEN}FastAPI${NC}  -> http://localhost:8000"
echo -e "  ${MAGENTA}Flower${NC}   -> http://localhost:5555"
echo

echo -e "${GRAY}If services were started in GUI terminals, close those windows to stop them.${NC}"
echo -e "${GRAY}If background fallback was used, check *.log and stop with: kill \$(cat *.pid)${NC}"
