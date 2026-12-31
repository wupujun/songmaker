"""用户声音的保存，以及调用 Seed-VC 把歌换成用户的声音。不依赖 torch。"""
import os
import subprocess
from pathlib import Path

from .config import CFG, SCRIPTS_DIR, SEEDVC_DIR, VOICE_DIR, VOICE_FILE
from .gpu import freest_gpu
from .util import FFMPEG


import json
import wave
from array import array
from threading import RLock
from uuid import uuid4
from tempfile import TemporaryDirectory

_guard = RLock()


def catalog():
    with _guard:
        index = VOICE_DIR / "profiles.json"
        if index.exists():
            return json.loads(index.read_text(encoding="utf8"))
        items = {"legacy": "我的声音"} if VOICE_FILE.is_file() else {}
        return {"items": items, "current": next(iter(items), None)}


def _save(data):
    temp = VOICE_DIR / "profiles.tmp"
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(VOICE_DIR / "profiles.json")


def paths(key):
    if key == "legacy":
        return VOICE_FILE, VOICE_FILE
    folder = VOICE_DIR / key
    return folder / "raw.wav", folder / "clean.wav"


def select(key=None):
    with _guard:
        data = catalog()
        key = key or data["current"]
        if key not in data["items"] or not paths(key)[1].is_file():
            raise ValueError("请先在「声音管理」添加或选择一个声音。")
        if data["current"] != key:
            data["current"] = key
            _save(data)
        return key, data["items"][key], paths(key)[1]


def manage(action, key=None, name="", audio=None):
    name = (name or "").strip()
    with _guard:
        data = catalog()
        items = data["items"]
        if action != "add" and key not in items:
            raise ValueError("请先选择声音。")
        if action == "archive":
            del items[key]
            data["current"] = next(iter(items), None)
            _save(data)
            return "已从列表移除，录音仍保留在本机。"
        if not name or len(name) > 40:
            raise ValueError("请填写 1–40 个字符的声音名称。")
        if any(v.casefold() == name.casefold() for k,v in items.items() if k != key or action == "add"):
            raise ValueError("名称已使用，请换一个。")
        if action == "add":
            if not audio:
                raise ValueError("请录音或上传音频。")
            key = uuid4().hex
            with TemporaryDirectory(dir=VOICE_DIR) as tmp:
                raw, clean = Path(tmp)/"raw.wav", Path(tmp)/"clean.wav"
                filters = ("highpass=f=65,afftdn=nr=8:nf=-45:tn=1,"
                           "acompressor=threshold=0.16:ratio=1.6:attack=15:release=180,"
                           "volume={gain},alimiter=limit=0.85:level=false:latency=true")
                gain = 1
                for src,dst in [(audio,raw),(raw,clean)]:
                    fx = [] if dst == raw else ["-af", filters.format(gain=gain)]
                    cmd = [FFMPEG,"-nostdin","-v","error","-protocol_whitelist","file,pipe",
                           "-i",str(src),"-vn","-t","60",*fx,"-ac","1","-ar","44100","-c:a","pcm_s16le",str(dst)]
                    if subprocess.run(cmd, capture_output=True).returncode:
                        raise ValueError("无法解码或优化音频，请换一段清晰的录音。")
                    with wave.open(str(dst)) as stream:
                        if stream.getnframes() < 2 * stream.getframerate():
                            raise ValueError("录音太短，请至少录制 2 秒。")
                        if dst == raw:
                            samples = array("h", stream.readframes(stream.getnframes()))
                            peak = max(abs(min(samples)), abs(max(samples)))
                            if peak < 32:
                                raise ValueError("没有检测到有效声音，请检查麦克风。")
                            gain = min(4, 24576 / peak)
                Path(tmp).rename(VOICE_DIR / key)
        items[key] = name
        data["current"] = key
        _save(data)
        return "已保存并选用「" + name + "」。"




def clone(song, out, shift: int = 0, reference=None) -> subprocess.CompletedProcess:
    """在空闲显存最多的显卡上运行 scripts/clone_sing.py。调用方负责加 GPU 锁。"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=freest_gpu(),
               PATH=os.path.expanduser("~/.local/bin:") + os.environ.get("PATH", ""))
    steps = CFG.get("voice", {}).get("diffusion_steps", 20)
    return subprocess.run([str(SEEDVC_DIR / ".venv/bin/python"), str(SCRIPTS_DIR / "clone_sing.py"),
                           str(Path(song).resolve()), str(reference or select()[2]), str(Path(out).resolve()), str(int(shift)), str(steps)],
                          cwd=SEEDVC_DIR, env=env, capture_output=True, text=True)


def save_extracted(digest, title, wav):
    with _guard:
        data = catalog()
        base = (title.strip() or "歌曲人声")[:32]
        used = {n.casefold() for n in data["items"].values()}
        name = base
        number = 1
        while name.casefold() in used:
            number += 1
            name = f"{base} ({number})"
        manage("add", name=name, audio=wav)
        updated = catalog()
        key = updated["current"]
        updated.setdefault("extracted", {})[digest] = key
        updated["current"] = data.get("current") or key
        _save(updated)
        return key, name
