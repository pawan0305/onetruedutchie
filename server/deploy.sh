#!/usr/bin/env bash
# Deploy or update OneTrueDutchie's private GPU backend on a Linux + NVIDIA server
# and expose it privately over Tailscale Serve HTTPS (tailnet-only).
#
# Usage (from repo root):
#   bash server/deploy.sh <ssh-host> [tailscale-https-port]
# Example:
#   bash server/deploy.sh my-gpu-server 8448
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash server/deploy.sh <ssh-host> [tailscale-https-port]" >&2
  exit 1
fi
SSH_HOST="$1"
TS_PORT="${2:-8448}"
REMOTE_DIR="/opt/onetruedutchie-server"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "▶ Syncing server/ to ${SSH_HOST}:${REMOTE_DIR}..."
ssh "$SSH_HOST" "mkdir -p ${REMOTE_DIR} /var/lib/onetruedutchie/data /var/lib/onetruedutchie/models/llm /var/lib/onetruedutchie/models/onnx-asr /etc/onetruedutchie && chmod 700 /etc/onetruedutchie"
COPYFILE_DISABLE=1 tar -C "$SCRIPT_DIR" --exclude='__pycache__' --exclude='.env' -cf - . | ssh "$SSH_HOST" "tar -C ${REMOTE_DIR} -xf -"

echo "▶ Configuring token, model weights, and starting containers on ${SSH_HOST}..."
ssh "$SSH_HOST" bash -s -- "$REMOTE_DIR" "$TS_PORT" <<'REMOTE_EOF'
set -euo pipefail
REMOTE_DIR="$1"
TS_PORT="$2"

TOKEN_FILE="/etc/onetruedutchie/api_token"
if [[ ! -f "$TOKEN_FILE" ]]; then
  python3 -c "import secrets; print(secrets.token_urlsafe(32))" > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
fi
API_TOKEN="$(cat "$TOKEN_FILE")"

ENV_FILE="${REMOTE_DIR}/.env"
if [[ ! -f "$ENV_FILE" ]]; then
  cp "${REMOTE_DIR}/.env.example" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
fi
# Always keep DUTCHIE_API_TOKEN synced with /etc/onetruedutchie/api_token
sed -i "s|^DUTCHIE_API_TOKEN=.*|DUTCHIE_API_TOKEN=${API_TOKEN}|" "$ENV_FILE"

set -a
source "$ENV_FILE"
set +a

MODEL_PATH="${DUTCHIE_MODELS_DIR}/llm/${LLM_MODEL_FILE}"
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "▶ Downloading GGUF model ${LLM_MODEL_FILE}..."
  curl -fL --progress-bar -o "${MODEL_PATH}.tmp" "$LLM_MODEL_URL"
  mv "${MODEL_PATH}.tmp" "$MODEL_PATH"
fi

cd "$REMOTE_DIR"
docker compose up -d --build --remove-orphans

echo "▶ Exposing privately on Tailscale Serve HTTPS port ${TS_PORT} (tailnet-only)..."
tailscale serve --bg --https="${TS_PORT}" "http://127.0.0.1:${DUTCHIE_PORT:-18765}"

echo "✓ Deployment complete!"
REMOTE_EOF
