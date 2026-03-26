#!/usr/bin/env bash
# Stop all Iris services spawned by start_all.sh.

GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo -e "${CYAN}Stopping Iris services...${NC}"

# Stop processes using PID files
for name in fastapi celery_worker flower; do
    pid_file="$SCRIPT_DIR/${name}.pid"
    if [ -f "$pid_file" ]; then
        pid=$(cat "$pid_file")
        if kill -0 "$pid" >/dev/null 2>&1; then
            echo -e "Killing $name (PID: $pid)..."
            kill "$pid" >/dev/null 2>&1
        fi
        rm -f "$pid_file"
    fi
done

# Fallback: kill by command pattern
echo -e "${CYAN}Cleaning up remaining instances via pkill...${NC}"
pkill -f "uvicorn main:app" >/dev/null 2>&1 || true
pkill -f "celery -A celery_app worker" >/dev/null 2>&1 || true
pkill -f "celery -A celery_app flower" >/dev/null 2>&1 || true

echo -e "${GREEN}All services have been stopped successfully.${NC}"
