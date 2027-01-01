# 给 AI 助手的说明

SongMaker 是本地的 AI 写歌工作室。你可能要**用它做歌**，或者**改它的代码**。

## 用它做歌

```bash
python -m songstudio.cli providers      # 模型装好没有
python -m songstudio.cli voices         # 可用的声音
python -m songstudio.cli schema         # create 接受的字段（JSON Schema）
echo '{"lyrics": "[Verse]\n春风吹过山冈\n河水流向远方", "caption": "warm folk, acoustic guitar", "title": "山冈", "seconds": 60}' \
  | python -m songstudio.cli create -
```

- 没有显卡或只是试一下，加 `--mock`，用 `uv run python -m songstudio.cli …`。真的生成要用 ACE-Step 环境里的 Python，并先设好显卡：`export CUDA_VISIBLE_DEVICES=$(python3 -m songstudio.gpu)`。
- 标准输出只有一个 JSON：成功时 `ok` 是 `true`，作品路径在 `files`；失败时原因在 `error.message`。进度在标准错误，每行一个 JSON。
- 退出码：0 成功；1 没做成；2 请求写错，照 `error.message` 改好再试；3 工作室开着、正占用显卡，**不要自己去关它**，先问用户。
- 歌词由你来写，每句一行，用 `[Verse]`、`[Chorus]` 分段。不要用没有授权的歌词。
- 只用用户自己的声音，或本人明确同意的声音。
- 你听不到好不好听。做完把文件给用户听，不要替他下结论。

## 改代码

- 先看 [docs/architecture.md](docs/architecture.md)，再看 [CONTRIBUTING.md](CONTRIBUTING.md)。
- 提交前跑这两条，都不需要显卡：

  ```bash
  uv run ruff check .
  uv run python -m unittest discover -s tests
  ```

- 新的流程放在 `songstudio/workflows/`，不要写进 `ui.py`。新的模型照 `songstudio/providers/base.py` 写。
- 加了验收标准，就在 [docs/acceptance.md](docs/acceptance.md) 写一行，并写同编号的测试。
- 会影响声音的改动，要请人听改动前后的歌，不能只靠测试。同一个 `seed` 也做不出同一首，见 docs/acceptance.md。
- 不要提交录音、模型、密钥、个人路径或没有授权的歌词。不要抄 Seed-VC（GPL-3.0）的代码。
