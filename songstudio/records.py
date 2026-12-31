"""Portable song records. A song and its JSON/LRC always share a stem."""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def read(path):
    try:
        data = Path(path).with_suffix(".json").read_text(encoding="utf-8-sig")
        obj = json.loads(data)
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path, data):
    dst = Path(path).with_suffix(".json")
    tmp = dst.with_suffix(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def new(**fields):
    return dict(schema=1, id=uuid4().hex, created=datetime.now().astimezone().isoformat(), **fields)


def timings(text):
    rows = []
    for line in text.splitlines():
        tags = re.findall(r"\[(\d+):(\d{2}(?:\.\d+)?)\]", line)
        words = re.sub(r"\[[^\]]+\]", "", line).strip()
        if words:
            rows.extend((int(m)*60 + float(s), words) for m, s in tags)
    return sorted(rows, key=lambda x: x[0])


def lrc(path):
    try:
        if Path(path).with_suffix(".lrc").is_symlink():
            return ""
        return Path(path).with_suffix(".lrc").read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return ""


def save_lrc(path, text):
    if not timings(text):
        raise ValueError("请提供带时间戳的歌词，例如 [00:12.50]第一句")
    target = Path(path).with_suffix(".lrc")
    tmp = target.with_suffix(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def available(path):
    return not any(path.with_suffix(ext).exists() for ext in (".mp3", ".json", ".lrc"))


def publish(audio, dst, source=None, **fields):
    """Publish audio last, after the companions are ready. Never overwrite an existing version."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not available(dst):
        raise ValueError("已有同名版本，请稍后重试或先重命名。")
    data = read(source or audio)
    text = lrc(source or audio)
    if source:
        data.update(new(parent_id=data.get("id"), source_at_creation=Path(source).name))
        speed = fields.get("tempo", 100) / 100
        if speed != 1:
            def scaled(match):
                t = round((int(match[1])*60 + float(match[2]))*100 / speed)
                return f"[{t//6000:02d}:{t%6000/100:05.2f}]"
            text = re.sub(r"\[(\d+):(\d{2}(?:\.\d+)?)\]", scaled, text)
            if data.get("bpm"):
                data["bpm"] = round(float(data["bpm"])*speed, 2)
            if data.get("duration"):
                data["duration"] = round(float(data["duration"])/speed, 2)
    if not data:
        data = new()
    data.update(fields)
    data.update(file=dst.name)
    tmp = dst.with_suffix(f".{uuid4().hex}.tmp")
    try:
        shutil.copyfile(audio, tmp)
        write(dst, data)
        if timings(text):
            save_lrc(dst, text)
        tmp.rename(dst)
    except Exception:
        for ext in (".json", ".lrc"):
            dst.with_suffix(ext).unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)
    return dst
