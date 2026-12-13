#!/usr/bin/env bash
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ ! -x .venv/bin/python ]; then
  echo "Окружение не найдено. Сначала выполните: ./setup.sh"
  exit 1
fi

mkdir -p logs inbox library reports models

NV_DIR="$(find "$ROOT/.venv" -type d -path '*/site-packages/nvidia' -print -quit 2>/dev/null || true)"
if [ -n "$NV_DIR" ]; then
  NV_LIBS="$(find "$NV_DIR" -type f -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd: -)"
  if [ -n "$NV_LIBS" ]; then
    export LD_LIBRARY_PATH="$NV_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

worker_pid_valid() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  [ -r "/proc/$pid/cmdline" ] || return 1
  local cmdline cwd
  cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
  [[ "$cmdline" == *worker.py* ]] || return 1
  # N13: не трогаем чужой worker.py из другого каталога.
  [[ "$cmdline" == *"$ROOT"* || "$cwd" == "$ROOT" ]] || return 1
}

stop_worker() {
  if [ ! -f .worker.pid ]; then
    echo "PID-файл обработчика не найден"
    return 0
  fi
  local pid
  pid="$(cat .worker.pid)"
  if ! worker_pid_valid "$pid"; then
    echo "PID-файл устарел или не принадлежит worker.py, удаляю"
    rm -f .worker.pid
    return 0
  fi
  kill -TERM -- "$pid" 2>/dev/null || true
  echo "Отправлен SIGTERM обработчику $pid"
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "Обработчик не завершился за 10 секунд"
    return 1
  fi
  rm -f .worker.pid
  echo "Обработчик остановлен"
}

case "${1:-}" in
  stop)
    stop_worker
    exit 0
    ;;
  worker)
    exec env PYTHONUNBUFFERED=1 .venv/bin/python worker.py
    ;;
  once)
    exec env PYTHONUNBUFFERED=1 .venv/bin/python worker.py --once
    ;;
  migrate)
    exec env PYTHONUNBUFFERED=1 .venv/bin/python worker.py --migrate
    ;;
  setup)
    exec ./setup.sh
    ;;
esac

if [ -f .worker.pid ]; then
  existing="$(cat .worker.pid)"
  if ! worker_pid_valid "$existing"; then
    rm -f .worker.pid
  fi
fi

# also treat active .worker.lock as running worker (same authority as worker.py)
worker_lock_active() {
  .venv/bin/python - <<'PYLOCK' >/dev/null 2>&1
import fcntl
from pathlib import Path
p=Path('.worker.lock')
if not p.exists():
    raise SystemExit(1)
with p.open('a+', encoding='utf-8') as fh:
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        raise SystemExit(1)
    except OSError:
        raise SystemExit(0)
PYLOCK
}

if worker_lock_active; then
  echo "Обработчик уже запущен (lock active)"
elif [ ! -f .worker.pid ]; then
  nohup env PYTHONUNBUFFERED=1 .venv/bin/python worker.py >> logs/worker.log 2>&1 &
  echo "$!" > .worker.pid
  echo "Обработчик запущен, PID $!"
fi

exec .venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port "${PORT:-8501}" \
  --server.headless true \
  --browser.gatherUsageStats false
