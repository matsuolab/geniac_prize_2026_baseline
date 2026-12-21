#!/usr/bin/env bash
# Entrypoint of the ASPIRE DMPO submission image (v0.2).
#
# Serves the models the way the v0.1 evaluation did, on one B300: a scene-description
# server (thinking on, low effort), a code-writing server (thinking off, with the DMPO
# adapter) and Molmo2-8B for pointing. Then runs the agent against the gateway.
# capx.submission.runner starts the perception and IK servers each task config lists.
#
# Every server listens on a Unix socket in CAPX_SOCKET_DIR (a 0700 directory), never on
# a TCP port: vdm.sock, code.sock and molmo.sock here, sam3/graspnet/pyroki.sock from the
# runner. v0.1 served the same three models on TCP 8110, 8111 and 8123.
#
# Env:
#   CAPX_MODEL_PATH       Qwen3.8-27B weights (submission.yaml `weights`)
#   CAPX_ADAPTER_PATH     DMPO adapter directory
#   CAPX_MOLMO_PATH       Molmo2-8B weights
#   CAPX_SAM3_CHECKPOINT  sam3.pt, read by the SAM3 server the runner starts
#   CAPX_VDM_GPU_UTIL / CAPX_CODE_GPU_UTIL / CAPX_MOLMO_GPU_UTIL  memory shares
#   CAPX_CODE_MAX_SEQS    requests the code-writing server runs at once (default 32)
#   CAPX_SERVE_TIMEOUT_S  how long to wait for each server (default 1800)
#   CAPX_RUNNER_CONFIG    runner YAML (default env_configs/gateway/runner.yaml)
#   CAPX_OUTPUT_DIR       writable directory for logs and artifacts (bound in)
#   CAPX_SOCKET_DIR       0700 directory for the sockets (default $HOME/.capx/sockets)
set -euo pipefail
cd /workspace/capx

MODEL=Qwen/Qwen3.8-27B
MODEL_PATH="${CAPX_MODEL_PATH:?CAPX_MODEL_PATH is required}"
ADAPTER_PATH="${CAPX_ADAPTER_PATH:?CAPX_ADAPTER_PATH is required}"
MOLMO_MODEL=allenai/Molmo2-8B
MOLMO_PATH="${CAPX_MOLMO_PATH:?CAPX_MOLMO_PATH is required}"
LORA_NAME=dmpo-all
TEMPLATE=/workspace/capx/aspire/qwen38_low_reasoning.jinja
RUNNER_CONFIG="${CAPX_RUNNER_CONFIG:-env_configs/gateway/runner.yaml}"
[[ "${RUNNER_CONFIG}" = /* ]] || RUNNER_CONFIG="/workspace/capx/${RUNNER_CONFIG}"
SERVE_TIMEOUT_S="${CAPX_SERVE_TIMEOUT_S:-1800}"
SERVE=(/opt/venv-serve/bin/python -m vllm.entrypoints.openai.api_server)

export CAPX_SOCKET_DIR="$(realpath -m "${CAPX_SOCKET_DIR:-${HOME}/.capx/sockets}")"
# Creates the directory 0700, refuses one other users can enter, and checks the
# socket paths fit the kernel's limit.
read -r VDM_SOCKET CODE_SOCKET MOLMO_SOCKET < <(python -c '
from capx.utils.unix_http import ensure_private_dir, resolve_socket
paths = [resolve_socket(n) for n in ("vdm.sock", "code.sock", "molmo.sock")]
ensure_private_dir(paths[0].parent)
print(*paths)
')

LOGS="${CAPX_AGENT_LOG_DIR:-${CAPX_OUTPUT_DIR:-/tmp/capx-aspire}/logs}"
mkdir -p "${LOGS}"

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${HOME}/.triton}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${HOME}/.cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${HOME}/.cache/torchinductor}"
mkdir -p "${TRITON_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}"
# No network here, so flashinfer cannot fetch prebuilt kernels for this GPU.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_JIT=0
export PYTORCH_NVFUSER_DISABLE=1
export TORCH_CUDA_ARCH_LIST=10.0
export TOKENIZERS_PARALLELISM=false
# The Robosuite APIs point with Molmo through this URL. The LIBERO skill library of
# v0.1 lists point_prompt_molmo only if TCP 127.0.0.1:8122 answers; nothing listens
# there, as in v0.1, because the adapter was trained on LIBERO prompts without it.
export CAPX_MOLMO_URL="http+unix://molmo.sock/v1"
export CAPX_MOLMO_MODEL="${MOLMO_MODEL}"

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT

free_socket() {  # socket: vLLM binds the socket itself and fails on a file a dead server left
    local socket=$1 rc=0
    [[ -S "${socket}" ]] || return 0
    curl -s -o /dev/null --max-time 5 --unix-socket "${socket}" http://localhost/ || rc=$?
    if (( rc != 7 )); then
        echo "[aspire] a server is already listening on ${socket}" >&2
        exit 1
    fi
    rm -f "${socket}"
}

wait_up() {  # name pid socket log
    local name=$1 pid=$2 socket=$3 log=$4
    local deadline=$(( SECONDS + SERVE_TIMEOUT_S ))
    until curl -sf --max-time 10 --unix-socket "${socket}" "http://localhost/health" > /dev/null 2>&1; do
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "[aspire] ${name} died during startup; last log lines:" >&2
            tail -40 "${log}" >&2
            exit 1
        fi
        if (( SECONDS > deadline )); then
            echo "[aspire] ${name} did not become healthy within ${SERVE_TIMEOUT_S}s" >&2
            tail -40 "${log}" >&2
            exit 1
        fi
        sleep 5
    done
    echo "[aspire] ${name} ready after ${SECONDS}s"
}

# One at a time: two servers starting together each count the other's weights as used
# memory while sizing the KV cache, and fail. The umask keeps each socket owner-only.
free_socket "${VDM_SOCKET}"
( umask 077; exec "${SERVE[@]}" --uds "${VDM_SOCKET}" \
    --model "${MODEL_PATH}" --served-model-name "${MODEL}" \
    --dtype bfloat16 --max-model-len 262144 \
    --gpu-memory-utilization "${CAPX_VDM_GPU_UTIL:-0.30}" --max-num-seqs 8 \
    --reasoning-parser qwen3 \
    --attention-backend TRITON_ATTN --mm-encoder-attn-backend TORCH_SDPA \
    --limit-mm-per-prompt '{"image": 16, "video": 2}' \
    --chat-template "${TEMPLATE}" ) > "${LOGS}/vllm_vdm.log" 2>&1 &
PIDS+=($!)
wait_up "scene-description server" "$!" "${VDM_SOCKET}" "${LOGS}/vllm_vdm.log"

# No reasoning parser here: thinking is off, so the raw output is the answer, which is
# what the adapter was trained on. Robosuite's ensemble sends 9 requests per decision from
# every lane, so this server gets the larger share (as v0.1b): at 0.30 and 8 requests at
# once, requests queued up and trials ran out of Robosuite's time budget.
free_socket "${CODE_SOCKET}"
( umask 077; exec "${SERVE[@]}" --uds "${CODE_SOCKET}" \
    --model "${MODEL_PATH}" --served-model-name "${MODEL}" \
    --dtype bfloat16 --max-model-len 262144 \
    --gpu-memory-utilization "${CAPX_CODE_GPU_UTIL:-0.48}" --max-num-seqs "${CAPX_CODE_MAX_SEQS:-32}" \
    --attention-backend TRITON_ATTN --mm-encoder-attn-backend TORCH_SDPA \
    --limit-mm-per-prompt '{"image": 16, "video": 2}' \
    --chat-template "${TEMPLATE}" \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --enable-lora --max-lora-rank 32 --max-loras 1 \
    --lora-modules "${LORA_NAME}=${ADAPTER_PATH}" ) > "${LOGS}/vllm_code.log" 2>&1 &
PIDS+=($!)
wait_up "code-writing server" "$!" "${CODE_SOCKET}" "${LOGS}/vllm_code.log"

free_socket "${MOLMO_SOCKET}"
( umask 077; exec "${SERVE[@]}" --uds "${MOLMO_SOCKET}" \
    --model "${MOLMO_PATH}" --served-model-name "${MOLMO_MODEL}" \
    --dtype bfloat16 --max-model-len 16384 \
    --gpu-memory-utilization "${CAPX_MOLMO_GPU_UTIL:-0.12}" --max-num-seqs 8 \
    --trust-remote-code --enforce-eager \
    --attention-backend TRITON_ATTN --max-num-batched-tokens 32768 \
    --mm-encoder-attn-backend TORCH_SDPA ) > "${LOGS}/vllm_molmo.log" 2>&1 &
PIDS+=($!)
wait_up "Molmo server" "$!" "${MOLMO_SOCKET}" "${LOGS}/vllm_molmo.log"

# Run from a writable directory: the agent executes generated code that saves files by
# relative path. task_map entries resolve against the runner config's directory.
OUT="${CAPX_OUTPUT_DIR:-/tmp/capx-aspire/outputs}"
mkdir -p "${OUT}"
cd "${OUT}"
python -m capx.submission.run \
    --config-path "${RUNNER_CONFIG}" \
    --output-dir "${OUT}" "$@"
