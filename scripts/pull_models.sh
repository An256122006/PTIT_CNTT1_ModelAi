#!/usr/bin/env bash
# Tải sẵn các model AI phổ biến vào container Ollama trên VPS.
# Cách dùng:
#   chmod +x scripts/pull_models.sh
#   ./scripts/pull_models.sh                          # Tải bộ mặc định
#   ./scripts/pull_models.sh qwen2.5:7b gemma3:4b     # Chỉ tải các model chỉ định

set -euo pipefail

if [[ "$#" -gt 0 ]]; then
  MODELS=("$@")
else
  MODELS=(
    "qwen2.5:7b"
    "llama3.1:8b"
    "deepseek-r1:8b"
    "gemma3:4b"
  )
fi

echo "==> Kiểm tra container ai-ollama..."
if ! docker compose ps --status running ollama | grep -q "ollama"; then
  echo "Container ollama chưa chạy. Hãy chạy: docker compose up -d"
  exit 1
fi

for model in "${MODELS[@]}"; do
  echo ""
  echo "==> Đang pull model: ${model} ..."
  docker compose exec -T ollama ollama pull "${model}"
done

echo ""
echo "==> Danh sách model hiện có trong Ollama:"
docker compose exec -T ollama ollama list
