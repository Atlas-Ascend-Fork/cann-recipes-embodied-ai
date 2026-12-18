#!/bin/bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Check the TinyAstral planner service: wait for the health endpoint, send one
# chat request, and optionally replay recorded harness requests.
#
#   PORT           service port (default: 8000)
#   TA_SERVED_NAME served model name, the same variable the server launched by
#                  run_infer.sh reads (default: qwen; SERVED_NAME is an alias)
#   WAIT_SECONDS   how long to wait for the health endpoint (default: 600)
#   REQUESTS       JSONL of recorded harness requests; when set, the upstream
#                  smoke_service.py replays them (image inputs, tool calls)
#   SAM3_PORT      when set, also check the SAM3 service health endpoint
#   DRY_RUN=1      print the final commands without running them
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$RECIPE_REPO_ROOT/.." && pwd)"
TINYASTRAL_ROOT="${TINYASTRAL_ROOT:-$WORKSPACE_ROOT/TinyAstral}"
PORT="${PORT:-8000}"
SERVED_NAME="${TA_SERVED_NAME:-${SERVED_NAME:-qwen}}"
WAIT_SECONDS="${WAIT_SECONDS:-600}"
BASE="http://127.0.0.1:$PORT"
SMOKE="$TINYASTRAL_ROOT/serving/npu/smoke_service.py"

payload='{"model":"'"$SERVED_NAME"'","messages":[{"role":"user","content":"Reply with the single word: ready"}],"temperature":0.0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
chat_command=(
    curl -sS -m 120 "$BASE/v1/chat/completions"
    -H "Content-Type: application/json"
    -H "Authorization: Bearer EMPTY"
    -d "$payload"
)
smoke_command=(python3 "$SMOKE" "$BASE/v1" "$SERVED_NAME" "${REQUESTS:-}" --n 6)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[DRY_RUN] curl -fsS $BASE/health  (retry for up to ${WAIT_SECONDS}s)"
    printf '[DRY_RUN]'
    printf ' %q' "${chat_command[@]}"
    printf '\n'
    if [[ -n "${REQUESTS:-}" ]]; then
        printf '[DRY_RUN]'
        printf ' %q' "${smoke_command[@]}"
        printf '\n'
    fi
    if [[ -n "${SAM3_PORT:-}" ]]; then
        echo "[DRY_RUN] curl -fsS http://127.0.0.1:$SAM3_PORT/health"
    fi
    exit 0
fi

command -v curl >/dev/null 2>&1 || {
    echo "[ERROR] Required command not found: curl" >&2
    exit 1
}

echo "[INFO] Waiting for $BASE/health (weight loading and graph capture)"
deadline=$((SECONDS + WAIT_SECONDS))
until curl -fsS -m 5 "$BASE/health" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
        echo "[ERROR] $BASE/health did not answer within ${WAIT_SECONDS}s; check the server log." >&2
        exit 1
    fi
    sleep 5
done
echo "[INFO] Planner service is healthy"

reply="$("${chat_command[@]}")" || {
    echo "[ERROR] The chat request failed; check the server log." >&2
    exit 1
}
echo "$reply"
if ! grep -q '"choices"' <<<"$reply"; then
    echo "[ERROR] The chat request did not return a completion." >&2
    exit 1
fi
echo "[INFO] Chat request OK"

if [[ -n "${REQUESTS:-}" ]]; then
    [[ -f "$SMOKE" ]] || {
        echo "[ERROR] TinyAstral smoke test not found: $SMOKE" >&2
        echo "[ERROR] Run ./manipulation/tinyastral/src/scripts/setup.sh first." >&2
        exit 1
    }
    [[ -f "$REQUESTS" ]] || {
        echo "[ERROR] Request file not found: $REQUESTS" >&2
        exit 1
    }
    "${smoke_command[@]}"
fi

if [[ -n "${SAM3_PORT:-}" ]]; then
    sam3_health="$(curl -fsS -m 10 "http://127.0.0.1:$SAM3_PORT/health")" || {
        echo "[ERROR] SAM3 service at http://127.0.0.1:$SAM3_PORT/health did not return success." >&2
        exit 1
    }
    echo "$sam3_health"
    echo "[INFO] SAM3 service is healthy"
fi
