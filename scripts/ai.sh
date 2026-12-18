#!/usr/bin/env bash
# Helper CLI siêu gọn cho Multi-Model AI Gateway.
#
# Cài 1 lần vào ~/.bashrc (hoặc ~/.zshrc):
#   echo 'export AI_URL="http://<EC2_IP>:8000"' >> ~/.bashrc
#   echo 'export AI_KEY="<API_KEY>"' >> ~/.bashrc
#   echo 'source /opt/modelAi/scripts/ai.sh' >> ~/.bashrc
#   source ~/.bashrc
#
# Cách dùng:
#   ai Hello                          # hỏi model mạnh nhất (#1 mặc định)
#   ai ds Hello                       # hỏi DeepSeek (alias ngắn: pro, neon, ds, fast, lite...)
#   ai 2 "So sánh TCP và UDP"         # hỏi theo thứ hạng sức mạnh (1 = mạnh nhất)
#   ai -m                             # xem danh sách model từ mạnh -> yếu
#   echo "Tóm tắt đoạn này" | ai ds   # pipe nội dung từ stdin

_ai_default_key() {
  if [[ -n "${AI_KEY:-}" ]]; then
    printf '%s' "$AI_KEY"
    return
  fi
  if [[ -n "${API_KEY:-}" ]]; then
    printf '%s' "$API_KEY"
    return
  fi
  local env_file
  for env_file in ".env" "/opt/modelAi/.env"; do
    if [[ -r "$env_file" ]]; then
      local line
      line="$(grep -E '^API_KEYS=' "$env_file" 2>/dev/null | head -n 1 || true)"
      if [[ -n "$line" ]]; then
        line="${line#API_KEYS=}"
        line="${line%%,*}"
        line="${line%\"}"
        line="${line#\"}"
        line="${line%\'}"
        line="${line#\'}"
        if [[ -n "$line" ]]; then
          printf '%s' "$line"
          return
        fi
      fi
    fi
  done
}

_ai_is_model_token() {
  local tok="$1"
  case "$tok" in
    @*|*/*) return 0 ;;
    groq|oss|toolcall|or|pro|kimi|neon|carbon|argon|hydrogen|ds|deepseek|glm|fast|flash|gemma31|gemma26|lite|lite31) return 0 ;;
    gpt-*|openai/*|scaledown/*|kimi-*|gemini-*|gemma-*|deepseek-*|glm-*|qwen*|llama*|vllm-*) return 0 ;;
  esac
  [[ "$tok" =~ ^[0-9]+$ ]]
}

ai() {
  local url="${AI_URL:-${BASE_URL:-http://127.0.0.1:8000}}"
  url="${url%/}"
  local key
  key="$(_ai_default_key)"

  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'USAGE'
Cách dùng lệnh ai:
  ai <câu hỏi>              Hỏi model nhanh nhất mặc định (#1: lite)
  ai <alias|số> <câu hỏi>   Chọn model theo alias (lite, lite31, fast, ds, pro...) hoặc số (1, 2, ...)
  ai @<model> <câu hỏi>     Ép chọn bất kỳ tên model nào
  ai -m                     Xem danh sách model xếp từ nhanh -> chậm
  echo "..." | ai [model]   Đọc câu hỏi từ stdin
USAGE
    return 0
  fi

  if [[ -z "$key" ]]; then
    echo "Thiếu AI_KEY (hoặc API_KEY). Hãy chạy: export AI_KEY='<API_KEY>'" >&2
    return 1
  fi

  if [[ "${1:-}" == "-m" || "${1:-}" == "--models" ]]; then
    curl -sS -u ":$key" "$url/m"
    return $?
  fi

  local model=""
  local question=""

  if [[ ! -t 0 ]]; then
    if [[ $# -eq 1 ]]; then
      model="${1#@}"
    elif [[ $# -ge 2 ]] && _ai_is_model_token "$1"; then
      model="${1#@}"
      shift
      question="$*"
    elif [[ $# -ge 1 ]]; then
      question="$*"
    fi
    local stdin_text
    stdin_text="$(cat)"
    if [[ -n "$question" && -n "$stdin_text" ]]; then
      question="${question}"$'\n\n'"${stdin_text}"
    elif [[ -n "$stdin_text" ]]; then
      question="$stdin_text"
    fi
  else
    if [[ $# -eq 0 ]]; then
      ai -h
      return 1
    fi
    if [[ $# -ge 2 ]] && _ai_is_model_token "$1"; then
      model="${1#@}"
      shift
      question="$*"
    else
      question="$*"
    fi
  fi

  if [[ -z "$question" ]]; then
    echo "Câu hỏi trống. Ví dụ: ai ds Hello" >&2
    return 1
  fi

  local endpoint="$url/q"
  if [[ -n "$model" ]]; then
    endpoint="$url/q/$model"
  fi

  curl -sS -u ":$key" "$endpoint" --data-binary "$question"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  ai "$@"
fi
