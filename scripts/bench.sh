#!/usr/bin/env bash
# ACE-Step 测速（60 秒民谣，pt 后端：语言模型 / 关 CFG / 只用主模型）。先 scripts/stop.sh 腾出显存。
set -euo pipefail
cd "$(dirname "$0")/.."
ACE_DIR=$(python3 -c "import tomllib,os;print(os.path.expanduser(tomllib.load(open('config.toml','rb'))['paths']['ace_step_dir']))")
export PATH="$HOME/.local/bin:$PATH" PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$(python3 -m songstudio.gpu --explain)
export CUDA_VISIBLE_DEVICES
"$ACE_DIR/.venv/bin/python" scripts/bench_ace.py "${1:-pt}" "${2:-lm,lm_nocfg,dit}" "${3:-60}" 2>&1 | grep -E "^(load|pt_|vllm_|dit_|\{)"
