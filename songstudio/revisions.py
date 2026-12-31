"""Replace one selected recording, retaining its previous audio, metadata and LRC."""
from datetime import datetime
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4

from . import library, records

_lock = RLock()


def publish_version(token, audio, source=None, kind=None, **fields):
    """Allocate a title across the whole family without touching the selected files."""
    with _lock:
        original = resolve(token)
        title = library.parse(original.stem)["title"]
        root = re.sub(r" \((?:[2-9]|[1-9]\d+)\)$", "", title) or title
        pattern = re.compile(re.escape(root) + r" \((\d+)\)$", re.I)
        numbers = [int(m[1]) for path in library.files()
                   if (m := pattern.fullmatch(library.parse(path.stem)["title"]))]
        number = max([1, *numbers]) + 1
        stamp = datetime.now().strftime("-%m%d-%H%M%S")
        suffix = "-" + kind if kind else ""
        while True:
            new_title = f"{root} ({number})"
            dest = original.with_name(new_title + stamp + suffix + ".mp3")
            if records.available(dest):
                break
            number += 1
        records.publish(audio, dest, source, title=new_title, kind=kind or "AI 原唱",
                        previous_id=records.read(original).get("id"),
                        edited_from=original.name, **fields)
        return new_title


def revision(path):
    def stamp(p):
        if p.is_symlink():
            raise ValueError("无法修改链接文件")
        if p.exists():
            st = p.stat()
            return st.st_ino, st.st_size, st.st_mtime_ns
    return (path.name, *(stamp(path.with_suffix(s)) for s in (".mp3", ".json", ".lrc")))


def resolve(token):
    if token:
        for path in library.files():
            if path.name == token[0] and revision(path) == token:
                return path
    raise ValueError("歌曲已更改或已移走，请回到作品库重新选择。")


def replace(token, audio, source=None, **fields):
    path = resolve(token)
    if not Path(audio).stat().st_size:
        raise ValueError("新音频为空，已保留原曲。")
    with TemporaryDirectory(dir=path.parent, prefix=".render-") as tmp:
        staged = Path(tmp) / path.name
        records.publish(audio, staged, source, previous_id=records.read(path).get("id"), **fields)
        with _lock:
            resolve(token)
            backup = path.parent / "_历史版本" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
            backup.mkdir(parents=True)
            old = backup / path.name
            library.move_bundle(path, old)
            try:
                library.move_bundle(staged, path)
            except Exception:
                library.move_bundle(old, path)
                raise
            library.clear_cache(path)
    return path
