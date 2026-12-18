#!/usr/bin/env bash
# Script test nhanh các endpoint hỏi đáp AI qua curl.
# Cách dùng:
#   BASE_URL=http://localhost:8000 API_KEY=sk-change-me-key-1 ./scripts/test_curl.sh

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
API_KEY="${API_KEY:-sk-change-me-key-1}"
MODEL="${MODEL:-gemini-3.5-flash-lite}"

echo "=== 1. Health Check ==="
curl -sS "${BASE_URL}/health"
echo -e "\n"

echo "=== 2. Danh sách Model (GET /v1/models) ==="
curl -sS "${BASE_URL}/v1/models" \
  -H "Authorization: Bearer ${API_KEY}"
echo -e "\n"

echo "=== 3. Hỏi đáp chuẩn OpenAI (POST /v1/chat/completions) ==="
curl -sS "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"Trả lời ngắn gọn bằng tiếng Việt.\"},
      {\"role\": \"user\", \"content\": \"Docker là gì? Giải thích trong 2 câu.\"}
    ],
    \"temperature\": 0.7,
    \"max_tokens\": 256
  }"
echo -e "\n"

echo "=== 4. Hỏi đáp Streaming SSE (stream: true) ==="
curl -sS -N "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Đếm từ 1 đến 5.\"}
    ],
    \"stream\": true
  }"
echo -e "\n"

echo "=== 5. Endpoint rút gọn /v1/ask ==="
curl -sS "${BASE_URL}/v1/ask" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL}\",
    \"question\": \"Thủ đô của Việt Nam là gì?\",
    \"system\": \"Chỉ trả lời ngắn gọn.\"
  }"
echo -e "\n"
