#!/usr/bin/env bash
# Script cài đặt nhanh Docker + NVIDIA Container Toolkit trên VPS Ubuntu/Debian có GPU NVIDIA.
# Chạy trên VPS với quyền sudo:
#   chmod +x scripts/setup_vps.sh && sudo ./scripts/setup_vps.sh

set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Vui lòng chạy bằng sudo: sudo $0"
  exit 1
fi

echo "==> [1/4] Kiểm tra driver GPU NVIDIA..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "CẢNH BÁO: Chưa thấy nvidia-smi. Hãy cài NVIDIA driver trước khi chạy GPU container."
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

echo "==> [2/4] Cài đặt Docker Engine & Docker Compose plugin..."
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sh
  systemctl enable --now docker
else
  echo "Docker đã được cài: $(docker --version)"
fi

echo "==> [3/4] Cài đặt NVIDIA Container Toolkit..."
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  apt-get update -y
  apt-get install -y ca-certificates curl gnupg
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -y
  apt-get install -y nvidia-container-toolkit
fi

nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

echo "==> [4/4] Kiểm tra Docker nhận GPU NVIDIA..."
if command -v nvidia-smi >/dev/null 2>&1; then
  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
fi

echo ""
echo "Hoàn tất cài đặt VPS! Bước tiếp theo:"
echo "  1. cp .env.example .env && nano .env   # Đổi API_KEYS & ADMIN_API_KEY"
echo "  2. docker compose up -d --build"
echo "  3. ./scripts/pull_models.sh"
