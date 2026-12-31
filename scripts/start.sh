#!/usr/bin/env bash
# 启动 AI Song Studio（在 WSL 里运行）。自动安排两块显卡，然后用 ACE-Step 的 .venv 运行 python -m songstudio。
#   scripts/start.sh            正常启动
#   scripts/start.sh --ui-only  只起界面，不加载模型
set -euo pipefail
cd "$(dirname "$0")/.."
ACE_DIR=$(python3 -c "import tomllib,os;print(os.path.expanduser(tomllib.load(open('config.toml','rb'))['paths']['ace_step_dir']))")
PY="$ACE_DIR/.venv/bin/python"
export PATH="$HOME/.local/bin:$PATH:/usr/lib/wsl/lib:/mnt/c/Windows/System32:/mnt/c/Windows/System32/WindowsPowerShell/v1.0" PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$(python3 -m songstudio.gpu --explain)
export CUDA_VISIBLE_DEVICES
echo "[start] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
# 放在自己的范围里：内存不足时系统只停 SongMaker，不会让整个 WSL 反复重启。
if systemctl --user is-system-running >/dev/null 2>&1 || [ $? -eq 1 ]; then
  exec systemd-run --user --scope -q "$PY" -m songstudio "$@"
fi
exec "$PY" -m songstudio "$@"
