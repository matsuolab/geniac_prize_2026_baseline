#!/usr/bin/env bash
# Run inside the image (checks/README.md): start the image's entrypoint up to the point the agent would start, then
# ask each model server one question over its Unix socket. Needs one GPU and the weights the entrypoint reads.
set -uo pipefail
sed 's|^python -m capx.submission.run.*|echo SERVERS_UP; sleep 1800; exit 0 #|; /--config-path "\${RUNNER_CONFIG}"/d; /--output-dir "\${OUT}" "\$@"/d' \
    /workspace/capx/entrypoint.sh > /tmp/ep.sh
mkdir -p "${CAPX_OUTPUT_DIR}"
bash /tmp/ep.sh > "${CAPX_OUTPUT_DIR}/ep.log" 2>&1 &
EP=$!
for _ in $(seq 1 360); do
    grep -q SERVERS_UP "${CAPX_OUTPUT_DIR}/ep.log" && break
    kill -0 "${EP}" 2>/dev/null || break
    sleep 10
done
tail -20 "${CAPX_OUTPUT_DIR}/ep.log"
SOCK="$(realpath -m "${CAPX_SOCKET_DIR:-${HOME}/.capx/sockets}")"
ls -l "${SOCK}"
IMG=$(python - <<'P'
import base64, io
from PIL import Image
b = io.BytesIO(); Image.new("RGB", (64, 64), (200, 30, 30)).save(b, "PNG")
print("data:image/png;base64," + base64.b64encode(b.getvalue()).decode())
P
)
ask() {  # socket json
    curl -s -m 300 --unix-socket "${SOCK}/$1" http://localhost/v1/chat/completions -H 'Content-Type: application/json' -d "$2" | cut -c1-600
    echo
}
echo "--- code server: served models"
curl -s -m 60 --unix-socket "${SOCK}/code.sock" http://localhost/v1/models | python -c "import json,sys; print([m['id'] for m in json.load(sys.stdin)['data']])"
echo "--- code server with the adapter"
ask code.sock '{"model":"dmpo-all","max_tokens":60,"temperature":1.0,"messages":[{"role":"system","content":"You are a helpful assistant that generates Python code to directly solve the task."},{"role":"user","content":"Write python that prints 1."}]}'
echo "--- scene-description server with an image"
ask vdm.sock "{\"model\":\"Qwen/Qwen3.8-27B\",\"max_tokens\":300,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What colour is this?\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"${IMG}\"}}]}]}"
echo "--- Molmo"
ask molmo.sock "{\"model\":\"allenai/Molmo2-8B\",\"max_tokens\":60,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Point to the red square.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"${IMG}\"}}]}]}"
echo "--- the agent's own clients reach the servers"
python - <<'P'
from capx.integrations.vision.molmo import SERVICE_URL
from capx.utils import unix_http_client
print("molmo url", SERVICE_URL)
r = unix_http_client.get("http+unix://code.sock/v1/models", timeout=30)
print("code.sock via capx client:", r.status_code)
P
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "--- errors in server logs"
grep -lE "Traceback|DSLUserCodeError" "${CAPX_OUTPUT_DIR}"/logs/*.log
grep -hE "LoRA|lora" "${CAPX_OUTPUT_DIR}/logs/vllm_code.log" | tail -3 | cut -c1-220
kill "${EP}"
echo SMOKE_DONE
