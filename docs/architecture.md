# 架构

```
界面 ui.py            命令行 cli.py（人或 AI 助手）
        │                     │
        └──────────┬──────────┘
          流程 workflows/          做一首歌要走哪些步骤
                   │
       ┌───────────┴───────────┐
接口 providers/base.py     作品库 library / records / revisions
       │
       ├─ ACE-Step      engine.py                作曲和演唱
       ├─ Seed-VC       providers/seed_vc.py     换声
       ├─ Demucs        providers/demucs.py      分轨
       ├─ SoulX-Singer  providers/soulx.py       照谱唱
       └─ 模拟          providers/mock.py        测试用，不要显卡
```

- **上层只认接口。** 流程不知道用的是哪个模型，也不知道有没有网页。这些界线由 `tests/test_architecture.py` 检查。
- **显卡只有一把锁**，在 `gpu.py`。作曲引擎的 `generate`、`preview`、`polish`、`write_lyrics_builtin` 自己加锁，其他模型由调用方加锁。
- **作品是普通文件**：同名的 `.mp3`、`.json`、`.lrc`。先写好再改名，不覆盖旧作品。

## 换一个模型，或升级

1. 写一个类，照 `songstudio/providers/base.py` 里对应的接口实现方法。可以参照 `providers/seed_vc.py`，只有几十行。
2. 在 `config.toml` 里选用它。放在哪个包都行，不用改主程序：

   ```toml
   [providers]
   voice = "my_package.my_voice:MyVoice"
   ```

3. `python -m songstudio.cli providers` 看它认不认得、还缺什么。
4. 照 [acceptance.md](acceptance.md) 的“用真模型验收”跑一遍。原来的模型升级了，也是跑这一步。
5. 新模型的许可写进 [THIRD_PARTY.md](../THIRD_PARTY.md)。

模型的程序和主程序依赖冲突时，像 Seed-VC 那样装在它自己的环境里，用子进程调用。

## 不用显卡试用

```bash
uv run python -m songstudio --mock        # 界面，http://localhost:7860
uv run python -m songstudio.cli create 请求.json --mock
```

模拟的模型写出真的 mp3，但内容只是单音，用来测流程。作品放在 `data/mock`，不会混进你的作品库。

测试出错的情形时，给模拟的模型设 `fail`，它下一次调用就会失败：

```python
engine = providers.create("music", "mock")
engine.fail = "显存不足"
```

## 还没做完的

下面这些还没有照上面的分层走，会分几个 PR 陆续改：

- `edit`、`phrasing`、`resing`、`voice_only` 仍直接运行 Seed-VC 环境里的程序，所以重唱、改词、只换人声在模拟模式里用不了。
- 副歌预览、重唱等流程还写在 `ui.py` 里。
- 写词（llama-server、DeepSeek）和听写（Qwen3-ASR）还没有接口。
- `design.py` 和 `reference.py` 里，界面和逻辑还混在一起，所以流程间接依赖 Gradio。
