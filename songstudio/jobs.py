"""One active studio operation, including the time spent between GPU stages."""
from contextlib import contextmanager
from threading import Lock, Event
from .config import ROOT

_guard = Lock()
_active = None
BUSY = ROOT / "data/projects/.busy"  # batch work outside the studio leaves the GPU while this file is fresh


class Cancelled(Exception):
    pass


class Busy(Exception):
    pass


class Job:
    def __init__(self, name, cancellable):
        self.name = name
        self.cancellable = cancellable
        self.cancelled = Event()
        self.saving = False


@contextmanager
def alone():
    """Ask batch work outside the studio to leave the GPU for now."""
    BUSY.parent.mkdir(parents=True, exist_ok=True)
    BUSY.touch()
    try:
        yield
    finally:
        BUSY.unlink(missing_ok=True)


@contextmanager
def start(name, cancellable=True):
    global _active
    with _guard:
        if _active:
            raise Busy(f"「{_active.name}」尚未结束，请等待完成后再试。本次请求未排队。")
        _active = Job(name, cancellable)
    try:
        with alone():
            yield _active
    finally:
        with _guard:
            _active = None


def cancel():
    with _guard:
        if not _active:
            return "当前没有正在生成的任务。"
        if not _active.cancellable or _active.saving:
            return f"「{_active.name}」正在处理，请等待完成。"
        _active.cancelled.set()
        return "正在取消，等待当前步骤安全停止…"


def stopping():
    job = _active
    return job is not None and job.cancelled.is_set()


def checkpoint():
    if stopping():
        raise Cancelled("已取消生成")


def saving():
    with _guard:
        checkpoint()
        if _active:
            _active.saving = True


def saved():
    """The save is done and the same operation goes on; it can be cancelled again."""
    with _guard:
        if _active:
            _active.saving = False


@contextmanager
def interruptible(model):
    """Stop the local PyTorch LM between decoding steps, never during a CUDA kernel."""
    checkpoint()
    hook = None
    if _active and hasattr(model, "register_forward_pre_hook"):
        hook = model.register_forward_pre_hook(lambda *_: checkpoint())
    try:
        yield
    finally:
        if hook is not None:
            hook.remove()
