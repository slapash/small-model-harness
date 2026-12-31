#!/usr/bin/env bash
# Linux desktop guardrail; the default process and its children die within ten minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
CACHE=${LFM_CACHE:-"$HOME/.cache/lfm3-audit"}
D=f72dfe953f534820b0cbbbff63b003fd2d43ced5
exec systemd-run --user --scope --quiet -p MemoryMax=4352M -p MemorySwapMax=0 \
    nice -n 10 timeout -k 3s 590s env -u PYTHONPATH -u PYTHONHOME HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false \
    "$CACHE/env/bin/python" -B -u -m lfm_runtime.server "$CACHE/$D" "$@"
