#!/usr/bin/env bash
# Entrypoint of the ASPIRE v0.1 DMPO submission image.
#
# Serves the models the way the v0.1 evaluation did, on one B300: a scene-description
# server (thinking on, low effort), a code-writing server (thinking off, with the DMPO
# adapter) and Molmo2-8B for pointing. Then runs the agent against the gateway.
# capx.submission.runner starts the perception and IK servers each task config lists.
#
# Env:
#   CAPX_MODEL_PATH       Qwen3.8-27B weights (submission.yaml `weights`)
#   CAPX_ADAPTER_PATH     DMPO adapter directory
#   CAPX_MOLMO_PATH       Molmo2-8B weights
#   CAPX_SAM3_CHECKPOINT  sam3.pt, read by the SAM3 server the runner starts
#   CAPX_VDM_GPU_UTIL / CAPX_CODE_GPU_UTIL / CAPX_MOLMO_GPU_UTIL  memory shares
#   CAPX_SERVE_TIMEOUT_S  how long to wait for each server (default 1800)
#   CAPX_RUNNER_CONFIG    runner YAML (default env_configs/gateway/runner.yaml)
#   CAPX_OUTPUT_DIR       writable directory for logs and artifacts (bound in)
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
VDM_PORT=8110
CODE_PORT=8111
# Not 8122: libero_reduced.py lists point_prompt_molmo only if 8122 answers, and the
# adapter was trained on LIBERO prompts without it, because v0.1 served Molmo elsewhere.
MOLMO_PORT=8123
SERVE_TIMEOUT_S="${CAPX_SERVE_TIMEOUT_S:-1800}"
SERVE=(/opt/venv-serve/bin/python -m vllm.entrypoints.openai.api_server --host 127.0.0.1)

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
export CAPX_MOLMO_URL="http://127.0.0.1:${MOLMO_PORT}/v1"
export CAPX_MOLMO_MODEL="${MOLMO_MODEL}"

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT

wait_up() {  # name pid port log
    local name=$1 pid=$2 port=$3 log=$4
    local deadline=$(( SECONDS + SERVE_TIMEOUT_S ))
    until curl -sf "http://127.0.0.1:${port}/health" > /dev/null 2>&1; do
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
# memory while sizing the KV cache, and fail.
"${SERVE[@]}" --port "${VDM_PORT}" \
    --model "${MODEL_PATH}" --served-model-name "${MODEL}" \
    --dtype bfloat16 --max-model-len 262144 \
    --gpu-memory-utilization "${CAPX_VDM_GPU_UTIL:-0.30}" --max-num-seqs 8 \
    --reasoning-parser qwen3 \
    --attention-backend TRITON_ATTN --mm-encoder-attn-backend TORCH_SDPA \
    --limit-mm-per-prompt '{"image": 16, "video": 2}' \
    --chat-template "${TEMPLATE}" > "${LOGS}/vllm_vdm.log" 2>&1 &
PIDS+=($!)
wait_up "scene-description server" "$!" "${VDM_PORT}" "${LOGS}/vllm_vdm.log"

# No reasoning parser here: thinking is off, so the raw output is the answer, which is
# what the adapter was trained on.
"${SERVE[@]}" --port "${CODE_PORT}" \
    --model "${MODEL_PATH}" --served-model-name "${MODEL}" \
    --dtype bfloat16 --max-model-len 262144 \
    --gpu-memory-utilization "${CAPX_CODE_GPU_UTIL:-0.30}" --max-num-seqs 8 \
    --attention-backend TRITON_ATTN --mm-encoder-attn-backend TORCH_SDPA \
    --limit-mm-per-prompt '{"image": 16, "video": 2}' \
    --chat-template "${TEMPLATE}" \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --enable-lora --max-lora-rank 32 --max-loras 1 \
    --lora-modules "${LORA_NAME}=${ADAPTER_PATH}" > "${LOGS}/vllm_code.log" 2>&1 &
PIDS+=($!)
wait_up "code-writing server" "$!" "${CODE_PORT}" "${LOGS}/vllm_code.log"

"${SERVE[@]}" --port "${MOLMO_PORT}" \
    --model "${MOLMO_PATH}" --served-model-name "${MOLMO_MODEL}" \
    --dtype bfloat16 --max-model-len 16384 \
    --gpu-memory-utilization "${CAPX_MOLMO_GPU_UTIL:-0.28}" --max-num-seqs 8 \
    --trust-remote-code --enforce-eager \
    --attention-backend TRITON_ATTN --max-num-batched-tokens 32768 \
    --mm-encoder-attn-backend TORCH_SDPA > "${LOGS}/vllm_molmo.log" 2>&1 &
PIDS+=($!)
wait_up "Molmo server" "$!" "${MOLMO_PORT}" "${LOGS}/vllm_molmo.log"

# Run from a writable directory: the agent executes generated code that saves files by
# relative path. task_map entries are relative too, so keep them reachable.
OUT="${CAPX_OUTPUT_DIR:-/tmp/capx-aspire/outputs}"
mkdir -p "${OUT}"
ln -sfn /workspace/capx/env_configs "${OUT}/env_configs"
cd "${OUT}"
python -m capx.submission.run \
    --config-path "/workspace/capx/${RUNNER_CONFIG#/workspace/capx/}" \
    --output-dir "${OUT}" "$@"
