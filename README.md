# SongMaker（AI 写歌 Studio）

[![CI](https://github.com/wupujun/songmaker/actions/workflows/ci.yml/badge.svg)](https://github.com/wupujun/songmaker/actions/workflows/ci.yml)

在自己电脑上用开源模型写歌、唱歌、分轨和换声。界面和说明是中文。

*A local AI songwriting studio (Chinese UI): lyrics, music, singing, stem separation and voice conversion, built on open models. Code is MIT; the models are downloaded separately and have their own licenses, see [THIRD_PARTY.md](THIRD_PARTY.md). Use only your own voice, or a voice you have permission to use.*

> 个人项目，还在开发，只在作者的一台电脑上完整跑过：Windows 11 + WSL2 Ubuntu，RTX 5070 和 RTX 3060 两块 12 GB 显卡。别的配置可能要自己调。

![创作页的界面](docs/images/ui.png)

## 能做什么

| 环节 | 模型 / 工具 |
|---|---|
| 写词、风格、歌名 | 本机的 llama-server（推荐 Qwen 类模型），或 DeepSeek（联网，要自己的密钥） |
| 作曲和演唱 | ACE-Step 1.5 |
| 照原曲重唱、改词、照谱子唱（可选） | SoulX-Singer、HubertFA、Qwen3-ASR |
| 分轨 | Demucs htdemucs |
| 换成你的声音 | Seed-VC（10 到 20 秒参考录音） |
| 混音、变速变调 | FFmpeg |
| 界面 | Gradio |

- **创作**：写一句话或选风格模板，先听 30 秒预览，满意再生成完整版。
- **用我的声音唱**：录一小段自己的声音，完整版会多出“我的声音”版本。
- **我的作品**：播放、改名、删除（可找回）、送去分轨。
- **分轨编辑**：人声、鼓、贝斯、其他，各自调音量、静音、独奏，再导出。
- **谱子写歌、按歌写歌**：需要上面标“可选”的模型。

## 使用声音和歌曲的规矩

这个程序能换嗓音，也能模仿参考录音里的音色，所以请遵守：

- **只用你自己的声音，或者得到本人明确同意的声音。** 不要用来冒充歌手、公众人物或任何真人，也不要用来骗人。
- **公开发布时，写明是 AI 生成的**，不要让人以为是真人唱的。各地和各平台对 AI 内容的标注要求不同，请自己查清楚。
- **导入别人的歌、歌词和录音，要有相应的授权。** 翻唱、改词、公开传播通常都需要。程序能处理一首歌，不等于你有权发布它。
- 几个上游模型也明确禁止未经同意模仿他人，见 [THIRD_PARTY.md](THIRD_PARTY.md)。

本仓库不带任何录音、嗓音样本、有版权的歌曲数据和模型文件。

## 快速开始

先照 [docs/setup.md](docs/setup.md) 装好 ACE-Step 和 Seed-VC（模型要下载十几 GB），然后在 WSL 里：

```bash
scripts/check_env.sh      # 看还缺什么
scripts/start.sh          # 启动，浏览器打开 http://localhost:7860
scripts/stop.sh           # 停止
```

只想看界面，不加载模型：`scripts/start.sh --ui-only`。连 ACE-Step 也没装的话：`uv run python -m songstudio --ui-only`。

没有显卡，也想把流程点一遍：`uv run python -m songstudio --mock`，模型换成模拟的，只出单音。

设置都在 `config.toml`。作品默认放在 `data/library`。

## 哪些内容会联网

- 用 DeepSeek 写词时，描述和歌词会发给 DeepSeek。密钥只存在本机的 `data/settings/`，不会进仓库。
- 对歌词时，会把歌名和歌手发给 lrclib.net，可以在 `config.toml` 的 `[lyrics]` 里关掉。
- 第一次运行时，上游程序会自己下载模型。
- 录音不会上传。界面默认只在本机打开，没有登录功能，不要直接放到公网上。

## 测试和参与开发

不需要显卡和模型，要有 uv 和 ffmpeg：

```bash
uv sync
uv run python -m unittest discover -s tests
```

模块怎样划分、怎样换模型，见 [docs/architecture.md](docs/architecture.md)；怎样算通过，见 [docs/acceptance.md](docs/acceptance.md)。AI 助手请看 [AGENTS.md](AGENTS.md)，可以用命令行直接做歌。

怎样改代码、提 PR，见 [CONTRIBUTING.md](CONTRIBUTING.md)。发现安全漏洞，请照 [SECURITY.md](SECURITY.md) 私下报告。每一版改了什么，见 [CHANGELOG.md](CHANGELOG.md)。

## 许可证

本仓库的代码用 [MIT](LICENSE)。模型和上游程序各有各的许可，商用前请逐个确认，见 [THIRD_PARTY.md](THIRD_PARTY.md)。
