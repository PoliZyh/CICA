#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_PARENT="$(dirname "${PROJECT_DIR}")"

cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_PARENT}:${PROJECT_DIR}:${PYTHONPATH:-}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false

uv sync

uv run python main_qa_v8.py "$@"