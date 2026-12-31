"""通用小工具（不依赖 torch）。"""
import os
import re
import shutil
import threading
import time
from . import jobs
from pathlib import Path

FFMPEG = shutil.which("ffmpeg") or os.path.expanduser("~/.local/bin/ffmpeg")


def clean_title(t, max_len: int = 28) -> str:
    """把任意文字变成安全的文件名：只留文字、数字、空格和 . _ -（Windows/WSL 都能用）。"""
    t = re.sub(r"[《》「」『』\"'“”‘’]", "", str(t or ""))
    t = re.sub(r"[^\w\s.-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" ._-")
    return t[:max_len].strip(" ._-")


def with_ticker(fn, msg: str, est: float, t0: float, every: float = 2.0):
    """在后台线程运行 fn()；运行期间每 every 秒 yield 一条进度文字，结束时 yield fn 的返回值。

    用法：for x in with_ticker(...): if isinstance(x, str): 显示进度 else: 结果 = x
    注意：fn 内部如需加锁，锁要加在 fn 里（不要在调用 with_ticker 的线程里持锁等待）。
    """
    box = {}

    def target():
        try:
            box["r"] = fn()
        except BaseException as e:  # noqa: BLE001 - 原样抛回调用方
            box["e"] = e

    th = threading.Thread(target=target, daemon=True)
    jobs.checkpoint()
    th.start()
    s = time.time()
    try:
        while th.is_alive():
            el = time.time() - s
            left = f"预计还要约 {max(3, int(est - el))} 秒" if el < est else "快好了，再等一下"
            if jobs.stopping():
                yield "正在取消，等待当前步骤安全停止…"
            else:
                yield f"{msg}　已用 {int(el)} 秒，{left}（总计 {int(time.time() - t0)} 秒）"
            th.join(every)
    finally:
        th.join()
    jobs.checkpoint()
    if "e" in box:
        raise box["e"]
    yield box["r"]


def close_aside(holder, patience=60.0):
    """网页关掉时收掉它的进度生成器（holder.iterator）。with_ticker 会等任务做完，放在 Gradio 的主循环里等，整个网站都会卡住，所以在另一个线程里收。

    生成器被销毁时也会等，因此最后一个引用要留在那个线程里：holder 换成空的，这里也不留。
    """
    if not hasattr(holder.iterator, "close"):  # 已经收了
        return None
    box = [holder.iterator]
    holder.iterator = iter(())

    def close():
        iterator, end = box.pop(), time.monotonic() + patience
        while True:
            try:
                iterator.close()
                break
            except ValueError as e:  # 正在取下一条进度，稍后再收
                if "already executing" not in str(e) or time.monotonic() > end:
                    raise
                time.sleep(.05)
    th = threading.Thread(target=close, daemon=True)
    th.start()
    return th


def copy_to(src, dst_dir: Path, name: str) -> Path | None:
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / name
        shutil.copy(src, dst)
        return dst
    except OSError:
        return None
