#!/usr/bin/env bash
# Runs on the GPU box from the unpacked repo: bash gpu/session.sh gpu/jobs_s1.yaml [--smoke]
# Rerunning resumes: finished jobs are listed in results/s1/timings.json and every output is resumable.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
JOBS="${1:?usage: session.sh JOBS_FILE [--smoke]}"
shift || true

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

# Core deps from the lock; the `gpu` group is skipped because CI pins it to the CPU torch wheel.
# CUDA torch comes from uv's backend auto-detection (reads the box's driver).
uv sync --frozen
uv pip install --torch-backend auto torch transformers accelerate
# --no-sync below: a plain `uv run` would re-sync to the lock and replace CUDA torch.

IMAGE="$(uv run --no-sync python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['image'])" "$JOBS")"
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

sudo mkdir -p /models && sudo chown "$USER" /models
mkdir -p results/s1
uv run --no-sync python -m codeperf.gpu_session "$JOBS" "$@" 2>&1 | tee -a results/s1/session.log
