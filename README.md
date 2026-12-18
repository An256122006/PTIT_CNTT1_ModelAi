# Multi-Model AI Q&A Gateway (FastAPI + Gemini / Ollama / vLLM + CI/CD)

Hệ thống API hỏi đáp AI đa model chuẩn **OpenAI API** gọi qua `curl`, hỗ trợ chạy song song nhiều nhà cung cấp & model:
- **NVIDIA NIM** (mặc định mạnh nhất: **`kimi-k3.1-pro`** / `moonshotai/kimi-k3.1-pro`, kèm **`glm-5.3-flash`** / `z-ai/glm-5.3-flash`, hỗ trợ mỗi model 1 API key riêng + tự động fallback khi 503/429).
- **OpenCode Inference** (**`deepseek-v4.1-flash-free`**, alias ngắn `deepseek` / `ds` qua `https://opencode.ai/inference/openai/v1`, có tự động fallback khi 429/503).
- **Google Gemini API** (`gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemma-4-31b-it`...) — siêu nhẹ (~70 MB RAM), chạy mượt ngay trên AWS EC2 Free Tier (1 GB RAM).
- **Self-hosted Ollama / vLLM** (`qwen2.5:7b`, `llama3.1:8b`, `deepseek-r1:8b`, `gemma3:4b`...) — bật khi triển khai trên VPS có GPU NVIDIA bằng Docker Compose.

---

## 1. Tính năng chính

- **Endpoint chuẩn OpenAI**: `GET /v1/models`, `POST /v1/chat/completions` (hỗ trợ cả JSON thường và **SSE streaming** `"stream": true`).
- **Endpoint tối giản**: `POST /v1/ask` chuyên cho lệnh `curl` hỏi đáp nhanh.
- **Bảo mật**: xác thực API Key (`Authorization: Bearer <API_KEY>` hoặc `X-API-Key`), giới hạn tốc độ (`RATE_LIMIT_RPM`), tách riêng `ADMIN_API_KEY`, mặc định fail-closed nếu chưa đặt `API_KEYS`.
- **CI/CD tự động qua GitHub Actions** ([.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)): tự động chạy `pytest` trên mỗi push/PR và tự động deploy lên AWS EC2 qua SSH khi push vào nhánh `main`.

---

## 2. Triển khai nhẹ trên AWS EC2 Ubuntu (không cần GPU/Docker)

Cấu trúc deploy tại `/opt/modelAi` chạy bằng `systemd` (`ai-gateway.service`):

```bash
# 1. Cài đặt lần đầu trên EC2:
sudo mkdir -p /opt/modelAi && sudo chown -R "$USER:$USER" /opt/modelAi
git clone <URL_REPO_GITHUB> /opt/modelAi
cd /opt/modelAi

# 2. Tạo file .env (KHÔNG commit lên Git):
cp .env.example .env
chmod 600 .env
nano .env
# Điền:
#   API_KEYS=sk-...
#   GEMINI_ENABLED=true
#   GEMINI_API_KEY=<Google Gemini API key của bạn>
#   OLLAMA_ENABLED=false

# 3. Cài venv, systemd service và khởi chạy:
chmod +x scripts/deploy_ec2.sh
bash scripts/deploy_ec2.sh
```

Kiểm tra log service trên EC2:

```bash
sudo systemctl status ai-gateway
sudo journalctl -u ai-gateway -f
```

> **Lưu ý AWS Security Group**: Mở inbound TCP port `8000` (hoặc mở port `80`/`443` nếu chạy sau Nginx reverse proxy theo mẫu `nginx/ai-gateway.conf.example`).

---

## 3. Cấu hình CI/CD tự động trên GitHub Actions

Workflow tại `.github/workflows/ci-cd.yml` tự động:
1. Chạy `pytest -v` và kiểm tra cú pháp YAML trên mọi push/PR.
2. Khi push vào `main` và test pass, tự động đóng gói code (giữ nguyên `.env` và `.venv` trên server), đẩy qua SSH lên EC2 và restart `ai-gateway.service` kèm kiểm tra `/health`.

### Thiết lập GitHub Secrets
Vào **Repository → Settings → Secrets and variables → Actions → New repository secret**, thêm 3 secret sau:

| Secret | Giá trị |
| :--- | :--- |
| `EC2_HOST` | Public IP hoặc domain của EC2 (vd: `52.65.124.206`) |
| `EC2_USER` | `ubuntu` |
| `EC2_SSH_KEY` | Private key SSH (tương ứng public key đã thêm vào `~/.ssh/authorized_keys` trên EC2) |

---

## 4. Ví dụ gọi API hỏi đáp qua `curl` (và lệnh rút gọn `ai`)

```bash
export U="http://<EC2_PUBLIC_IP>:8000"
export K="<GATEWAY_API_KEY>"
```

### 4.1. Cách gọi siêu ngắn (không cần nhớ header hay `?m=`)

Gateway hỗ trợ **HTTP Basic Auth (`-u :$K`)**, **chọn model ngay trên URL (`/q/<alias|số>`)** và **xem danh sách model từ mạnh → yếu (`GET /m`)**:

```bash
# Xem bảng xếp hạng model từ mạnh -> yếu (kèm số thứ tự 1, 2, 3... & alias ngắn)
curl -s -u :$K $U/m

# Hỏi model mạnh nhất mặc định (#1 - kimi-k3.1-pro)
curl -s -u :$K $U/q -d "Thủ đô Việt Nam là gì?"

# Hỏi model cụ thể bằng alias ngắn (ds, fast, neon, lite...) hoặc số thứ tự (1, 2, 6...)
curl -s -u :$K $U/q/ds -d "Hello"
curl -s -u :$K $U/q/1 -d "Giải thích Docker trong 1 câu"
```

Nếu dùng thường xuyên trên Linux/macOS/EC2, cài helper 1 lần để gõ cực ngắn:
```bash
echo 'export AI_URL="http://<EC2_PUBLIC_IP>:8000"' >> ~/.bashrc
echo 'export AI_KEY="<GATEWAY_API_KEY>"' >> ~/.bashrc
echo 'source /opt/modelAi/scripts/ai.sh' >> ~/.bashrc
source ~/.bashrc

# Sau đó chỉ cần gõ:
ai -m                     # xem danh sách model mạnh -> yếu
ai Hello                  # hỏi model mạnh nhất (#1)
ai ds Hello               # hỏi DeepSeek V4.1 Flash Free
ai 2 So sánh TCP và UDP   # hỏi model mạnh thứ #2
```

### 4.2. Kiểm tra sức khỏe (`GET /health`)
```bash
curl -sS "$U/health"
```

### 4.3. Xem danh sách model chuẩn OpenAI (`GET /v1/models`)
```bash
curl -sS "$U/v1/models" \
  -H "Authorization: Bearer $K"
```

### 4.4. Hỏi đáp chuẩn OpenAI (`POST /v1/chat/completions`)
```bash
# Model xếp từ mạnh -> yếu: kimi-k3.1-pro, gemini-4-neon, gemini-4-carbon, gemini-4-argon,
# gemini-4-hydrogen, deepseek-v4.1-flash-free, glm-5.3-flash, gemini-3.5-flash, gemma-4-31b-it, ...
curl -sS "$U/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $K" \
  -d '{
    "model": "kimi-k3.1-pro",
    "messages": [
      {"role": "system", "content": "Trả lời ngắn gọn bằng tiếng Việt."},
      {"role": "user", "content": "Docker là gì?"}
    ]
  }'
```

### 4.5. Hỏi đáp Streaming realtime (`"stream": true`)
```bash
curl -sS -N "$U/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $K" \
  -d '{
    "model": "deepseek-v4.1-flash-free",
    "messages": [{"role": "user", "content": "Đếm từ 1 đến 5"}],
    "stream": true
  }'
```

### 4.6. Endpoint hỏi đáp nhanh JSON (`POST /v1/ask`)
```bash
curl -sS "$U/v1/ask" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $K" \
  -d '{
    "model": "ds",
    "question": "Thủ đô của Việt Nam là gì?",
    "system": "Chỉ trả lời 1 câu ngắn."
  }'
```

---

## 5. Chạy thêm Self-hosted Ollama / vLLM trên VPS GPU NVIDIA

Khi chuyển sang VPS có GPU NVIDIA, bật `OLLAMA_ENABLED=true` trong `.env` và chạy:

```bash
chmod +x scripts/*.sh
sudo ./scripts/setup_vps.sh
docker compose up -d --build
./scripts/pull_models.sh
```

---

## 6. Chạy test cục bộ

```bash
pip install -r requirements-dev.txt
pytest -v
```
