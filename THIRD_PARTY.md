# 用到的模型和程序

本仓库**不包含**下面任何一项的代码或模型，都要自己从原处下载。许可查于 2026-12-31，以各项目当前的说明为准。这不是法律意见。

| 名称 | 用来做什么 | 写明的许可 | 要注意 |
|---|---|---|---|
| [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) | 作曲、演唱 | 代码和模型：MIT | 请看它的免责声明 |
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | 换嗓音 | 代码和模型：**GPL-3.0** | 上游已停止维护。把它和本程序打包在一起分发时，整包要按 GPL-3.0 的要求来 |
| [Demucs](https://github.com/adefossez/demucs) | 分轨 | 代码：MIT | **模型的许可，作者自己写明“不清楚”**，因为训练数据里有只许研究用的内容。商用前请另找依据或换模型 |
| [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) | 照谱唱、重唱（可选） | 代码和模型：Apache-2.0 | 说明里禁止未经授权冒充他人、制作欺骗性音频 |
| [SoulX-Singer-Preprocess](https://huggingface.co/Soul-AILab/SoulX-Singer-Preprocess)，内含 [ROSVOT](https://github.com/RickyL-2000/ROSVOT) 和 RMVPE | 取音高、扒谱（可选） | 模型页：Apache-2.0；ROSVOT 代码：MIT | ROSVOT 禁止未经本人同意生成其说话或歌声 |
| [HubertFA](https://github.com/wolfgitpr/HubertFA) | 对齐歌词（可选） | 代码：Apache-2.0 | 模型文件没有单独写明许可 |
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 听写（可选） | Apache-2.0 | |
| [LRCLIB](https://lrclib.net) | 查歌词（联网，可关） | 公开接口 | 歌词的版权属于原作者，查到不等于可以公开使用 |

`scripts/resing/voice_quality.py` 运行时会载入 Seed-VC 文件夹里的一个模块；其他地方都是把 Seed-VC 当成单独的程序来运行。

还用到这些程序包，各按自己的许可：Gradio、PyTorch、NumPy、SciPy、librosa、soundfile、pypinyin、onnxruntime、FFmpeg 等。
