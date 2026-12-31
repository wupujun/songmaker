"""用 Ollama 里的 Qwen3 按用户的一句话写歌词、风格描述和歌名。不依赖 torch。

用户给了诗句/歌词时：程序把原句原样放进副歌，模型只写其余段落（保证原句一字不改）。
"""
import json
import re

from . import ollama
from .util import clean_title

COMMON = """你是一位专业的华语/英文词曲作者。严格按照用户的要求写：主题、意象、情绪、风格、人称都要符合用户描述，不要自作主张换题材。
新写的句子必须原创，不要借用或拼贴其他诗人、歌手的现成名句。中文每句 5–10 个字，押韵、好唱。
caption 用中英双语描述曲风、主要乐器、人声类型和情绪（不写歌手名字，不写 BPM）。
title 是歌名：4–10 个字，概括用户输入的主题，不加书名号和标点。只输出 JSON。"""

FREE = COMMON + """
歌词用 [Intro] [Verse 1] [Pre-Chorus] [Chorus] [Verse 2] [Bridge] [Final Chorus] [Outro] 这类英文标签分段，长度适合 {dur} 秒的歌：{struct}。
输出格式：{{"title": "...", "caption": "...", "bpm": 整数, "lyrics": "..."}}"""

GIVEN = COMMON + """
用户提供了下面这些原句，它们会被原样作为副歌，你不需要也不能再写它们：
{lines}
你的任务：围绕这些原句的意象、典故和情感，写其余段落的新歌词，每段内容都不同、层层推进，并与原句押韵、风格一致。
不要在你写的段落里重复或改写原句。
输出格式：{{"title": "...", "caption": "...", "bpm": 整数, "verse1": ["4 句"], "prechorus": ["2 句"], "verse2": ["4 句"], "bridge": ["2–4 句"]}}"""

FILLER = (r"(帮我|请|给我|用这首诗|用这段歌词|用下面的歌词|写一首|写首|生成一首|做一首|来一首|一首|一支|关于|有关|"
          r"的歌曲|的歌|歌曲|a song about|a song|write|song about)")


def _struct(dur):
    if dur <= 75:
        return "一段主歌 + 一段副歌"
    if dur <= 150:
        return "两段主歌 + 两次副歌"
    return "两段主歌、预副歌、副歌重复、一段桥段、最后副歌"


def make_title(query: str) -> str:
    """不靠模型、从输入文字里直接取歌名（书名号优先）。"""
    m = re.search(r"《([^》]{1,20})》", query)
    if m:
        return clean_title(m.group(1))
    q = re.split(r"[：:\n]", query.strip())[0]
    q = re.sub(FILLER, "", q, flags=re.I)
    q = re.split(r"[，。,.!！?？；;]", q)[0]
    if re.search(r"[\u4e00-\u9fff]", q):
        q = re.sub(r"\s+", "", q)
        if len(q) > 12:  # 太长就在「的」处断开
            cut = q.rfind("的", 0, 12)
            q = q[:cut] if cut >= 4 else q[:12]
    else:
        out = []
        for w in q.split():
            if len(" ".join(out + [w])) > 28:
                break
            out.append(w)
        q = " ".join(out).title()
    return clean_title(q) or "未命名"


def extract_lines(query: str) -> list[str]:
    """找出用户给的诗句/歌词：冒号后、或多行文本里的短句。"""
    q = query.strip()
    part = re.split(r"[：:]", q, maxsplit=1)[1] if re.search(r"[：:]", q) else (q if "\n" in q else "")
    part = re.sub(r"《[^》]*》", "\n", part)
    segs = [s.strip() for s in re.split(r"[，。！？；,.!?;\n、]+", part)]
    cjk = [s for s in segs if 4 <= len(re.findall(r"[\u4e00-\u9fff]", s)) <= 14 and len(s) <= 16]
    if len(cjk) >= 2:
        return cjk
    en = [s for s in (l.strip() for l in part.split("\n")) if 3 <= len(s.split()) <= 16]
    return en if len(en) >= 2 else []


def _lst(x):
    if isinstance(x, str):
        x = re.split(r"[\n，。]", x)
    return [str(s).strip() for s in (x or []) if str(s).strip()]


def _parse(msg: str) -> dict:
    msg = re.sub(r"<think>.*?</think>", "", msg, flags=re.S).strip()
    return json.loads(msg[msg.find("{"): msg.rfind("}") + 1])


def assemble_given(given: list[str], d: dict, duration: float) -> str:
    chorus = "\n".join(given)
    v1, pre, v2, br = (_lst(d.get(k)) for k in ("verse1", "prechorus", "verse2", "bridge"))
    parts = [("Intro", ""), ("Verse 1", "\n".join(v1)), ("Pre-Chorus", "\n".join(pre)), ("Chorus", chorus)]
    if duration > 75:
        parts += [("Verse 2", "\n".join(v2)), ("Pre-Chorus", "\n".join(pre)), ("Chorus", chorus)]
    if duration > 150:
        parts += [("Bridge", "\n".join(br)), ("Final Chorus", chorus)]
    parts += [("Outro", given[-1])]
    return "\n\n".join(f"[{k}]" + (f"\n{v}" if v else "") for k, v in parts if v or k == "Intro")


def write(query: str, lang: str = "zh", duration: float = 180, model: str | None = None, ask=None) -> dict:
    """返回 {title, caption, lyrics, bpm, mode('free'|'given'), given, model}；失败抛异常。"""
    ask = ask or ollama.chat
    if not model:
        st = ollama.status()
        if not st["up"] or not st["model"]:
            raise RuntimeError(st["message"])
        model = st["model"]
    lang_hint = "歌词用中文。" if lang == "zh" else "Lyrics must be in English."
    given = extract_lines(query)
    if given:
        d = _parse(ask(GIVEN.format(lines="\n".join(given)), f"{query}\n\n（{lang_hint}）", model))
        lyrics, mode = assemble_given(given, d, duration), "given"
    else:
        d = _parse(ask(FREE.format(dur=int(duration), struct=_struct(duration)), f"{query}\n\n（{lang_hint}）", model))
        lyrics = d.get("lyrics", "")
        lyrics, mode = ("\n".join(lyrics) if isinstance(lyrics, list) else str(lyrics)), "free"
    try:
        bpm = int(float(d.get("bpm")))
    except (TypeError, ValueError):
        bpm = None
    title = make_title(query) if re.search(r"《[^》]+》", query) else (clean_title(d.get("title")) or make_title(query))
    return {"title": title, "caption": str(d.get("caption", "")).strip(), "lyrics": lyrics.strip(), "bpm": bpm,
            "mode": mode, "given": given, "model": model}
