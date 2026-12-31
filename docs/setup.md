# 从头安装（WSL2 Ubuntu，NVIDIA 显卡）

作者的机器是两块 12 GB 显卡。只有一块时，两个模型会放在同一块上，没有测过。

## 必需的

1. 装 uv：`curl -LsSf https://astral.sh/uv/install.sh | sh`
2. **ACE-Step 1.5**（作曲、演唱，模型约 10 GB）：

   ```bash
   git clone https://github.com/ACE-Step/ACE-Step-1.5 ~/ACE-Step-1.5
   cd ~/ACE-Step-1.5 && uv sync && .venv/bin/acestep-download
   ```

   作者用的是提交 `2e59c9d`。
3. **Seed-VC 和 Demucs**（换嗓音、分轨）。Seed-VC 自己写的 torch 2.4 不支持 RTX 50 系列，所以这里装新一点的：

   ```bash
   git clone https://github.com/Plachtaa/seed-vc ~/seed-vc
   cd ~/seed-vc && uv venv -p 3.10 .venv
   uv pip install --python .venv/bin/python torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python .venv/bin/python numpy==1.26.4 scipy==1.13.1 librosa==0.10.2 "huggingface-hub<1" munch==4.0.0 einops==0.8.0 descript-audio-codec==1.0.0 pydub transformers==4.46.3 soundfile pyyaml accelerate demucs
   ```

   模型在第一次用时自动下载。
4. **ffmpeg**：`sudo apt install ffmpeg`，再把它放到程序找的地方：`mkdir -p ~/.local/bin && ln -s "$(command -v ffmpeg)" ~/.local/bin/ffmpeg`
5. **拼音包**，在本仓库里运行：

   ```bash
   uv pip install --target data/models/soulx/pydeps pypinyin==0.56.0
   ```
6. 位置和上面不同的话，改 `config.toml` 的 `[paths]`。想把作品放在 Windows 里，也在这里改。
7. 运行 `scripts/check_env.sh`，再运行 `scripts/start.sh`。

## 写词的模型（二选一）

- **本机**：在 Windows 上运行 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 `llama-server`，端口 18085（可在 `config.toml` 的 `[llm]` 里改），载入一个会中文的模型。程序不会自动启动它。
- **DeepSeek**：在网页里填自己的密钥。写词的内容会发到 DeepSeek。

## 可选：照原曲重唱、改词、照谱子唱

不装这些，创作、换声和分轨照样能用。下面是作者机器上的文件夹布局，**还没有在一台新电脑上从头装过**，遇到问题欢迎提 issue。

| 放在哪里（本仓库的 `data/models/` 下面） | 内容 |
|---|---|
| `soulx/SoulX-Singer/` | [源码](https://github.com/Soul-AILab/SoulX-Singer)，加上[模型页](https://huggingface.co/Soul-AILab/SoulX-Singer)的 `model.pt` |
| `soulx/SoulX-Singer/pretrained_models/SoulX-Singer-Preprocess/rosvot/` | [预处理模型](https://huggingface.co/Soul-AILab/SoulX-Singer-Preprocess)的 `rosvot` 文件夹 |
| `hubertfa/model/1218_hfa_model_new_dict/` | [HubertFA v0.0.7](https://github.com/wolfgitpr/HubertFA/releases/tag/v0.0.7) 的 `1218_hfa_model_new_dict.zip`，解压后要有 `model.onnx` |
| `asr/Qwen3-ASR-1.7B/` | [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 的全部文件 |

程序包装在单独的文件夹里，不动上面两个环境：

```bash
P=~/seed-vc/.venv/bin/python
uv pip install --python $P --target data/models/soulx/deps --no-deps accelerate==1.11.0 huggingface_hub==0.35.3 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 tokenizers==0.19.1 transformers==4.41.2
uv pip install --python $P --target data/models/soulx/rosdeps --no-deps importlib_resources mido==1.3.3 praat-parselmouth==0.4.7 pretty_midi==0.2.11 pyworld==0.3.5
uv pip install --python $P --target data/models/hubertfa/pydeps --no-deps onnxruntime==1.23.2 flatbuffers packaging protobuf
uv pip install --python ~/ACE-Step-1.5/.venv/bin/python --target data/models/asr/pydeps qwen-asr==0.0.6
```

最后一条会连 torch 一起装；作者的文件夹里只留了 ACE-Step 环境没有的包。
