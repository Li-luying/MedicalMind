#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if ! command -v docker >/dev/null 2>&1; then
  echo "未检测到 Docker，请先安装并启动 Docker Desktop。" >&2
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "未检测到 Docker Compose v2，请升级 Docker Desktop。" >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  echo "未找到 .env，请先执行：cp .env.example .env，并填写 LLM_API_KEY。" >&2
  exit 1
fi

mkdir -p logs \
  mediZJ/knowledge/data \
  mediZJ/memory/data \
  mediZJ/data/uploads

docker compose up --build -d

host_port() {
  local service="$1"
  local container_port="$2"
  local published

  published="$(docker compose port "${service}" "${container_port}" 2>/dev/null || true)"
  if [[ -n "${published}" ]]; then
    echo "${published##*:}"
  else
    echo "${container_port}"
  fi
}

frontend_port="$(host_port frontend 80)"
backend_port="$(host_port backend 8000)"

echo
echo "MedicalMind 正在启动："
echo "  Web:    http://localhost:${frontend_port}"
echo "  API:    http://localhost:${backend_port}/docs"
echo "  状态:   docker compose ps"
echo "  日志:   docker compose logs -f backend frontend"
