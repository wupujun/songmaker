"""流程共用的东西：模型、显卡锁、进度和给用户看的错误。"""
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import gpu, providers


class WorkflowError(Exception):
    """做不下去，原因直接显示给用户。sticky：要用户做选择，提示不要自动消失。"""

    def __init__(self, text, sticky=False):
        super().__init__(text)
        self.sticky = sticky


@dataclass(frozen=True)
class Progress:
    """做到哪一步了。有值的项目表示已经定下来，可以先显示。"""
    text: str
    bpm: float | None = None
    started: bool = False       # 歌词、风格和速度都定了，开始作曲
    original: str | None = None  # 换声之前的原唱，已经可以听


@dataclass
class Studio:
    engine: Any
    lock: Callable = field(default=lambda: gpu.GPU_LOCK)

    @property
    def singer(self):
        return providers.get("singer")

    @contextmanager
    def room(self, mb):
        """占用显卡，并保证有一块空出 mb 显存；不够时才把写歌模型挪到内存（约 7GB，会占系统内存）。"""
        asked = time.time()
        with self.lock():
            self.engine.trim()
            enough = max((g["free"] for g in gpu.query()), default=0) >= mb
            with nullcontext() if enough else self.engine.lm_parked():
                print(f"重唱：等待显卡 {time.time() - asked:.1f} 秒，{'显存够' if enough else '已挪走写歌模型'}", flush=True)
                yield

    @contextmanager
    def alone(self):
        """占用显卡，并给别的模型腾出显存。"""
        with self.lock(), self.engine.lm_parked():
            yield
