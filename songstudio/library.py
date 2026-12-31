"""作品库：列出、解析、重命名、删除。不依赖 torch。

文件名约定：<歌名>-<MMDD>-<HHMMSS>[-<版本>].mp3，版本 ∈ {我的声音, 混音, 伴奏, 清唱}，没有版本 = AI 原唱。
分轨缓存在 data/stems/<文件名去掉.mp3>/ 下，重命名时一并改名。
"""
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .config import LIBRARY_DIR, LIBRARY_DIR_WIN, STEMS_DIR
from .util import clean_title
from . import records
from uuid import uuid4

KINDS = ["我的声音", "混音", "伴奏", "清唱"]
NAME_RE = re.compile(r"^(?P<title>.*?)(?P<stamp>-\d{4}-\d{6})(?:-(?P<kind>" + "|".join(KINDS) + r"))?$")
ICONS = {"我的声音": "🎙️ ", "混音": "🎛️ ", "伴奏": "🎼 ", "清唱": "🎤 "}
LABELS = {"伴奏": "伴奏版", "清唱": "清唱版"}


def parse(base: str) -> dict:
    """'璇玑图-1218-135342-我的声音' → {title, stamp, kind}；不符合约定时整个当歌名。"""
    m = NAME_RE.match(base)
    if not m:
        return {"title": base, "stamp": "", "kind": None}
    return {"title": m["title"], "stamp": m["stamp"], "kind": m["kind"]}


def files(lib: Path | None = None) -> list[Path]:
    lib = lib or LIBRARY_DIR
    lib.mkdir(parents=True, exist_ok=True)
    fs = [p for p in lib.iterdir() if p.suffix.lower() == ".mp3" and p.is_file() and not p.is_symlink()]
    return sorted(fs, key=lambda p: p.stat().st_mtime, reverse=True)


def _duration(p: Path) -> str:
    try:
        import soundfile as sf
        d = int(sf.info(str(p)).duration)
        return f"{d // 60}:{d % 60:02d}"
    except Exception:  # noqa: BLE001
        return "—"


def rows(fs: list[Path]) -> list[list[str]]:
    out = []
    for p in fs:
        info = parse(p.stem)
        kind = info["kind"]
        out.append([ICONS.get(kind, "🎵 ") + info["title"], LABELS.get(kind, kind or "AI 原唱"), _duration(p),
                    datetime.fromtimestamp(p.stat().st_mtime).strftime("%m-%d %H:%M")])
    return out


def rename(path, new_title: str, with_siblings: bool = True) -> list[tuple[str, str]]:
    """把歌名改成 new_title（保留时间戳和版本后缀）。with_siblings=True 时同一次生成的其他版本一起改。
    返回 [(旧文件名, 新文件名)]；冲突或非法名字抛 ValueError。"""
    path = Path(path)
    new_title = clean_title(new_title)
    if not new_title:
        raise ValueError("新名字不能为空（只能用文字、数字、空格和 . _ -）")
    info = parse(path.stem)
    targets = [path]
    if with_siblings and info["stamp"]:
        targets = [p for p in path.parent.glob(f"*{info['stamp']}*.mp3")
                   if parse(p.stem)["stamp"] == info["stamp"] and parse(p.stem)["title"] == info["title"]]
    plan = []
    for p in targets:
        pi = parse(p.stem)
        new_base = new_title + pi["stamp"] + (f"-{pi['kind']}" if pi["kind"] else "") if pi["stamp"] else new_title
        dst = p.with_name(new_base + ".mp3")
        if dst != p and not records.available(dst):
            raise ValueError(f"已经有同名的歌：{dst.name}")
        plan.append((p, dst))
    done = []
    for src, dst in plan:
        if src == dst:
            continue
        move_bundle(src, dst)
        data = records.read(dst)
        if data.get("schema") == 1:
            data.update(title=new_title, file=dst.name)
            records.write(dst, data)
        s_old, s_new = STEMS_DIR / src.stem, STEMS_DIR / dst.stem
        if s_old.is_dir() and not s_new.exists():
            s_old.rename(s_new)
        done.append((src.name, dst.name))
    return done


def move_bundle(src, dst):
    moved = []
    try:
        for old in (src.with_suffix(".json"), src.with_suffix(".lrc"), src):
            if old != src and not old.exists():
                continue
            target = dst.with_suffix(old.suffix)
            if target.exists() or old.is_symlink():
                raise ValueError(f"无法安全移动 {old.name}")
            old.rename(target)
            moved.append((old, target))
    except Exception:
        for old, target in reversed(moved):
            target.rename(old)
        raise


def selection(names):
    by_name = {p.name: p for p in files()}
    if not names or any(n not in by_name for n in names):
        raise ValueError("请刷新并重新选择要删除的歌曲。")
    return [(n, by_name[n].stat().st_mtime_ns, by_name[n].stat().st_size)
            for n in dict.fromkeys(names)]


def delete_batch(names, confirmed):
    if not confirmed or selection(names) != confirmed:
        raise ValueError("选择或文件已变化，请重新确认。")
    moved = []
    try:
        for name, _, _ in confirmed:
            src = LIBRARY_DIR / name
            moved.append((src, delete(src, clear=False)))
    except Exception:
        for src, dst in reversed(moved):
            move_bundle(dst, src)
        raise
    for src, _ in moved:
        clear_cache(src)
    return len(moved)


def clear_cache(path):
    cache = STEMS_DIR / path.stem
    if cache.resolve().parent == STEMS_DIR.resolve() and not cache.is_symlink():
        shutil.rmtree(cache, ignore_errors=True)


def delete(path, clear=True) -> Path:
    """移到作品库下的 _已删除（可找回），同时清掉分轨缓存。返回新位置。"""
    path = Path(path)
    trash = path.parent / "_已删除"
    trash.mkdir(exist_ok=True)
    dst = trash / path.name
    if not records.available(dst):
        dst = trash / f"{path.stem}-{uuid4().hex[:10]}{path.suffix}"
    move_bundle(path, dst)
    if clear:
        clear_cache(path)
    return dst


def open_folder():
    if LIBRARY_DIR_WIN:
        subprocess.Popen(["explorer.exe", LIBRARY_DIR_WIN])
