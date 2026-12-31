"""入口：python -m songstudio [--ui-only | --mock]

--ui-only：不加载模型，只启动界面（改界面布局时用，几秒就能起来；点生成会报错）。
--mock：模型换成模拟的，不用显卡也能点完整个流程。作品放在 data/mock，不会混进作品库。
命令行和 AI 助手用 python -m songstudio.cli。
"""
import shutil
import sys
import threading


def main():
    mock = "--mock" in sys.argv
    if mock:
        from .mockmode import turn_on
        turn_on()
    if not shutil.which("ffprobe"):
        print("[ffmpeg] 找不到 ffprobe，新版 Gradio 可能放不出歌。请安装完整的 ffmpeg（Ubuntu：sudo apt install ffmpeg）。", flush=True)
    from . import ollama, providers, ui
    threading.Thread(target=lambda: print("[llm]", ollama.status()["message"], flush=True), daemon=True).start()
    engine = None
    if "--ui-only" not in sys.argv:
        engine = providers.create("music")
        print("[engine] 模拟模式，不载入模型" if mock else "[engine] 正在加载模型（约 30 秒）…", flush=True)
        engine.load()
    ui.launch(ui.build_app(engine))


if __name__ == "__main__":
    main()
