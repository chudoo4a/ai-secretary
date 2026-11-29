#!/usr/bin/env bash
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

UV_BIN="${UV_BIN:-}"
if [ -z "$UV_BIN" ]; then
  UV_BIN="$(command -v uv || true)"
fi
if [ -z "$UV_BIN" ] && [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$HOME/.local/bin/uv"
fi
if [ -z "$UV_BIN" ]; then
  echo "uv не найден. Установите uv: https://docs.astral.sh/uv/"
  exit 1
fi

"$UV_BIN" python install 3.12
if [ ! -x .venv/bin/python ]; then
  "$UV_BIN" venv --python 3.12 .venv
fi
"$UV_BIN" pip install --python .venv/bin/python -r requirements.txt
if command -v nvidia-smi >/dev/null 2>&1; then
  "$UV_BIN" pip install --python .venv/bin/python -r requirements-gpu.txt
fi

mkdir -p inbox library reports logs models
echo "Окружение готово. Запуск: ./run.sh"
