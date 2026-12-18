#!/usr/bin/env bash
# Script triển khai / cập nhật nhẹ cho AWS EC2 Ubuntu (không cần Docker/GPU).
# Được gọi khi setup lần đầu và tự động bởi GitHub Actions CI/CD.

set -euo pipefail

APP_DIR="${APP_DIR:-/opt/modelAi}"
SERVICE_NAME="ai-gateway"

echo "==> [1/5] Kiểm tra Python venv tại ${APP_DIR}..."
cd "${APP_DIR}"

if [[ ! -x ".venv/bin/pip" ]]; then
  rm -rf .venv
  if ! python3 -m venv .venv 2>/dev/null; then
    rm -rf .venv
    sudo apt-get update -y
    sudo apt-get install -y python3-venv python3-pip
    python3 -m venv .venv
  fi
fi

echo "==> [2/5] Cài đặt / cập nhật dependencies..."
.venv/bin/pip install --no-cache-dir --upgrade pip >/dev/null
.venv/bin/pip install --no-cache-dir -r requirements.txt

echo "==> [3/5] Kiểm tra file .env..."
if [[ ! -f ".env" ]]; then
  echo "CẢNH BÁO: Chưa có ${APP_DIR}/.env — sao chép từ .env.example."
  echo "Hãy cập nhật API_KEYS và GEMINI_API_KEY trong ${APP_DIR}/.env!"
  cp .env.example .env
  chmod 600 .env
fi

echo "==> [4/5] Cài đặt và khởi động lại systemd service (${SERVICE_NAME})..."
sudo cp deploy/ai-gateway.service "/etc/systemd/system/${SERVICE_NAME}.service"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
sudo systemctl restart "${SERVICE_NAME}"

echo "==> [5/5] Kiểm tra trạng thái /health..."
for i in $(seq 1 15); do
  if curl -fsS http://127.0.0.1:8000/health; then
    echo ""
    echo "==> Deploy thành công!"
    exit 0
  fi
  sleep 1
done

echo "LỖI: Service không phản hồi /health sau 15s. Log gần nhất:"
sudo journalctl -u "${SERVICE_NAME}" -n 40 --no-pager
exit 1
