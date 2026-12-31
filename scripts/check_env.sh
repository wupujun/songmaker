#!/usr/bin/env bash
# 自检：看文件和环境在不在，再跑单元测试。不用显卡，不安装、不下载，也不改动数据。
cd "$(dirname "$0")/.." || exit 1
bad=0
ok() { if eval "$2" >/dev/null 2>&1; then echo "好  $1"; else echo "缺  $1"; bad=1; fi; }
opt() { if eval "$2" >/dev/null 2>&1; then echo "好  $1"; else echo "无  $1（可选）"; fi; }
dir() { python3 -c "import tomllib,os,sys;print(os.path.expanduser(tomllib.load(open('config.toml','rb'))['paths'][sys.argv[1]]))" "$1"; }
ACE=$(dir ace_step_dir); SVC=$(dir seedvc_dir); M=data/models
A=$ACE/.venv/bin/python; V=$SVC/.venv/bin/python
ok "ACE-Step 环境" "$A -c 'import torch, gradio, soundfile'"
ok "ACE-Step 模型" "test -d $ACE/checkpoints/acestep-v15-turbo"
ok "Seed-VC 环境（分轨、换声）" "$V -c 'import torch, librosa, demucs'"
ok "ffmpeg" "command -v ffmpeg || test -x \"\$HOME/.local/bin/ffmpeg\""
opt "唱歌模型 SoulX-Singer" "test -s $M/soulx/SoulX-Singer/model.pt"
opt "对齐模型 HubertFA" "find $M/hubertfa -name model.onnx | grep ."
opt "听写模型 Qwen3-ASR" "find $M/asr -name '*.safetensors' | grep ."
ok "单元测试" "$A -m unittest discover -s tests"
if [ $bad = 0 ]; then echo "必需的都在，可以直接用。"; else echo "有缺的，请看 docs/setup.md。"; exit 1; fi
