# 参与开发

欢迎提 issue 和 PR。较大的改动，请先开 issue 说一下想法。

## 准备

不需要显卡，也不用下载模型。要有 [uv](https://docs.astral.sh/uv/) 和 ffmpeg（Ubuntu：`sudo apt install ffmpeg`）：

```bash
git clone https://github.com/wupujun/songmaker && cd songmaker
uv sync
uv run python -m songstudio --mock       # 模型换成模拟的，流程能完整点一遍，http://localhost:7860
```

## 提交前

```bash
uv run ruff check .
uv run shellcheck scripts/*.sh
uv run python -m unittest discover -s tests
```

每个 PR 会自动跑同样的检查。没有装 ACE-Step 时，作曲引擎的 6 个测试会跳过；没有 ffprobe 时，网页的那一个也会跳过。

## 代码放在哪里

- `songstudio/`：界面和主程序，在 ACE-Step 的 Python 环境里运行。其中 `workflows/` 是流程，`providers/` 是第三方模型的接口和实现，见 [docs/architecture.md](docs/architecture.md)。
- `scripts/resing/`：重唱、对齐、扒谱的工具，当成单独的程序在 Seed-VC 的环境（Python 3.10）里运行，所以不要用 3.11 才有的写法。
- `prompts/`：风格模板。
- `tests/`：单元测试，不碰显卡和网络。

## 约定

- 改了行为就加测试，验收标准见 [docs/acceptance.md](docs/acceptance.md)；会影响声音的改动，请在 PR 里说明用什么显卡、怎样听过。
- 不要提交录音、模型、密钥，或没有授权的歌词和歌曲数据。
- 不要把 Seed-VC（GPL-3.0）的代码抄进来，见 [THIRD_PARTY.md](THIRD_PARTY.md)。
- 你提交的内容按本仓库的 [MIT 许可证](LICENSE)发布。
