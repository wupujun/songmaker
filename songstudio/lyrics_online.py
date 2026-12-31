"""按歌名和歌手在 LRCLIB（https://github.com/tranxuanthang/lrclib，公开接口，不用登录）查标准歌词。

只发送歌名和歌手，不发送音频。查到的只当文字用，时间一律由这个录音自己对齐；是不是同一首歌由听写结果来判断。
config.toml 的 [lyrics] online = false 可关闭。
"""
import json
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import CFG

URL = "https://lrclib.net/api/search?"
HEAD = re.compile(r"^\W*(作?词|作?曲|编曲|制作人?|监制|混音|和声|录音|吉他|演唱|歌手|专辑|原唱|翻唱|作詞|編曲|製作人?|監製|原唱|OP|SP|Lyrics?|Music|Composed|Written|Produced)\s*(by)?\s*[:：]", re.I)


def enabled():
    return bool(CFG.get("lyrics", {}).get("online", True))


def names(file):
    """文件名里的 (歌名, 歌手)，去掉版本说明。先后顺序不确定，查询时不区分。"""
    text = re.sub(r"\.(mp3|wav|flac|m4a|ogg)$", "", str(file).split(" · ")[0], flags=re.I)
    text = re.sub(r"[(（\[【].*?[)）\]】]", " ", text)
    parts = [re.sub(r"[?？!！_]+", " ", p).strip() for p in re.split(r"\s+[-–—]\s+|\s*[-–—]\s*(?=[一-鿿])|(?<=[一-鿿])\s*[-–—]\s*", text)]
    parts = [re.sub(r"\s+", " ", p) for p in parts if p]
    return parts[0] if parts else "", parts[1] if len(parts) > 1 else ""


def ask(params, tries=3):
    for n in range(tries):
        try:
            with urlopen(Request(URL + urlencode(params), headers={"User-Agent": "lyrics-lookup/1.0"}), timeout=15) as r:
                return json.load(r)
        except HTTPError as exc:
            if exc.code != 429 or n == tries - 1:
                raise
            time.sleep(3 * (n + 1))


def tidy(text, title=""):
    """去掉开头的制作信息和歌名行。"""
    rows = [r.strip() for r in text.replace("\r", "").splitlines()]
    rows = [r for r in rows if r and not HEAD.match(r)]
    if rows and title and (rows[0] == title or rows[0].startswith(title + " -") or names(rows[0])[0] == title):
        rows = rows[1:]
    return "\n".join(rows)


def search(file, seconds=None, most=3, ask=ask):
    """这首歌可能的歌词，时长接近的在前。查不到或连不上时返回空列表。"""
    title, artist = names(file)
    if not title:
        return []
    found = []
    try:
        for params in (dict(track_name=title, artist_name=artist), dict(q=f"{title} {artist}"), dict(track_name=artist, artist_name=title),
                       dict(track_name=title)) if artist else (dict(track_name=title),):
            found = [x for x in ask(params) or [] if (x.get("plainLyrics") or "").strip()]
            if found:
                break
    except (OSError, ValueError) as exc:
        print("查歌词：没有连上 LRCLIB。", exc, flush=True)
        return []
    if seconds:
        found.sort(key=lambda x: abs((x.get("duration") or 0) - seconds))
    out = {}
    for x in found:
        words = tidy(x["plainLyrics"], title)
        key = re.sub(r"\W", "", words)
        if key and key not in out:
            out[key] = dict(words=words, title=x.get("trackName") or "", artist=x.get("artistName") or "", duration=x.get("duration"))
    return list(out.values())[:most]
