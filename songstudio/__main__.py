"""入口：python -m songstudio [--ui-only]

--ui-only：不加载模型，只启动界面（改界面布局时用，几秒就能起来；点生成会报错）。
"""
import sys
import threading


def main():
    ui_only = "--ui-only" in sys.argv
    from . import ollama, ui
    threading.Thread(target=lambda: print("[llm]", ollama.status()["message"], flush=True), daemon=True).start()
    engine = None
    if not ui_only:
        from .engine import Engine
        print("[engine] 正在加载模型（约 30 秒）…", flush=True)
        engine = Engine()
        engine.load()
    ui.launch(ui.build_app(engine))


if __name__ == "__main__":
    main()
