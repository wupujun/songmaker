"""The style of the song a voice came from, and how it is combined with what the user asks for. No torch here."""
import hashlib
import json
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from . import jobs, voice
from .config import DATA_DIR, VOICE_DIR
from .util import FFMPEG

STORE = VOICE_DIR / "styles.json"
SOURCES = DATA_DIR / "analyses/sources"
LOCK = threading.RLock()
ASK, MINE, SONG, MIX, OFF = "先问我", "以我写的为准", "以原曲为准", "两种混合", "不用原曲风格"
MODES = [ASK, MINE, SONG, MIX]
# What people write, by group. Two styles clash when both are named and share no group; pop goes with everything.
GENRES = {
    "柔和": r"民谣|抒情|慢歌|古风|中国风|国风|爵士|轻音乐|摇篮曲|华尔兹|小夜曲|\bfolk\b|\bballad\b|\bgufeng\b|\bjazz\b|\bbossa|\blullaby|\bwaltz|\blo-?fi\b|\br&b\b|\bsoul\b",
    "摇滚": r"摇滚|金属|朋克|\brock\b|\bmetal\b|\bpunk\b|\bgrunge\b",
    "电子说唱": r"电子|电音|说唱|嘻哈|舞曲|迪斯科|蹦迪|\bedm\b|\belectronic\b|\btechno\b|\bhouse\b|\bhip-?hop\b|\brap\b|\btrap\b|\bdisco\b|\bdance\b",
}
OTHER = r"流行|\bpop\b|钢琴|吉他|小提琴|弦乐|古筝|二胡|笛|萨克斯|鼓|合成器|\bpiano\b|\bguitar\b|\bviolin\b|\bstrings?\b|\bsynth|\bdrums?\b|雷鬼|\breggae\b|乡村|\bcountry\b|布鲁斯|\bblues\b"
MOODS = {"欢快": "joyful, upbeat", "快乐": "joyful, upbeat", "开心": "joyful, upbeat", "激昂": "passionate, energetic", "热血": "energetic, driving",
         "悲伤": "sad", "伤感": "sad, sentimental", "忧伤": "sad, wistful", "忧郁": "melancholic", "安静": "quiet, intimate", "温柔": "tender",
         "治愈": "warm, healing", "浪漫": "romantic", "孤独": "lonely, introspective", "励志": "uplifting"}
SPEED = r"\d{2,3}\s*(?:bpm|拍)|快歌|慢歌|快节奏|慢节奏|节奏快|节奏慢|\bfast\b|\bslow\b|\buptempo\b"


LINE = re.compile(r"\n?[ \t]*原曲风格（([^）\n]*)）：([^\n]*)")
# Words of a style description for the page; the first that fits in each row of a group is used.
WORDS = [
    [(r"children", "儿歌"), (r"mandopop|c-pop|chinese pop", "华语流行"), (r"latin", "拉丁流行"), (r"indie rock", "独立摇滚"), (r"indie", "独立流行"), (r"\brock\b", "摇滚"), (r"gufeng|ancient style", "古风"),
     (r"synth-?pop", "合成器流行"), (r"bossa", "波萨诺瓦"), (r"jazz", "爵士"), (r"r&b|soul", "R&B"), (r"folk|singer-songwriter", "民谣"), (r"country", "乡村"), (r"hip-?hop|\brap\b|trap", "说唱"), (r"electronic|edm|dance", "电子"), (r"\bpop\b", "流行")],
    [(r"ballad", "抒情慢歌")],
    [(r"music-box", "八音盒音色")], [(r"piano", "钢琴")], [(r"nylon|acoustic guitar|fingerpick", "木吉他")], [(r"electric guitar", "电吉他")], [(r"guzheng", "古筝")], [(r"erhu", "二胡")], [(r"flute", "笛子")],
    [(r"string", "弦乐")], [(r"saxophone|\bsax\b", "萨克斯")], [(r"accordion", "手风琴")], [(r"synth", "合成器")], [(r"\bbass\b", "贝斯")], [(r"drum|percussion", "鼓")],
    [(r"sentimental|melanchol|\bsad\b|wistful", "感伤"), (r"romantic", "浪漫"), (r"cheerful|playful|joyful|bright|upbeat", "轻快"), (r"energetic|driving|powerful", "有力"), (r"intimate|gentle|tender|warm", "温柔")],
]


class Clash(ValueError):
    """The wish and the original style do not go together; the user has to choose."""


def _all():
    with LOCK:
        return json.loads(STORE.read_text(encoding="utf8")) if STORE.exists() else {}


def read(key):
    return _all().get(key or "", {})


def save(key, record):
    with LOCK:
        data = _all()
        data[key] = record
        temp = STORE.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
        temp.replace(STORE)


def digest_of(key):
    """Digest of the song a voice was taken from, without the number of the singer."""
    return next((d.split(":")[0] for d, k in voice.catalog().get("extracted", {}).items() if k == key), None)


def set_gender(key, who):
    """The user knows better than the program whether a voice is a man or a woman."""
    if key in voice.catalog()["items"] and who in ("male", "female"):
        save(key, dict(read(key), gender=who, told=True))


def source(key):
    path = SOURCES / (digest_of(key) or "-")
    return path if path.is_file() else None


def remember(path):
    """Keep a copy of a song, so that its style can be looked at later."""
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    dest = SOURCES / digest
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".part")
        temp.write_bytes(Path(path).read_bytes())
        temp.replace(dest)


def reach(wav):
    """Lowest, middle and highest usual pitch (MIDI) of a recorded voice."""
    from . import resing
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "range.json"
        try:
            resing.call("voice_range", Path(wav).resolve(), out, log=Path(tmp) / "log.txt")
            return json.loads(out.read_text(encoding="utf8")).get("range") or []
        except (ValueError, OSError) as exc:
            print("声音风格：没能量出音域。", exc, flush=True)
            return []


def gender(caption, pitch, alone=True):
    """The caption knows when it names one kind of singer; otherwise the pitch decides."""
    named = {w.lower() for w in re.findall(r"\b(female|male|woman|man)\b", caption or "", re.I)}
    named = {"female" if w in ("female", "woman") else "male" for w in named}
    if alone and len(named) == 1:
        return named.pop()
    return None if not pitch or 54 < pitch[1] < 64 else "female" if pitch[1] >= 64 else "male"  # high men and low women overlap


def ensure(key, engine=None, lock=None):
    """The style of a voice; looks at the song once when it is not known yet."""
    found = read(key)
    if found.get("caption") or found and not source(key):
        return found
    name = voice.catalog()["items"].get(key, "")
    record = dict(found, range=found.get("range") or reach(voice.paths(key)[1]))
    song = source(key)
    if song and engine and lock:
        try:
            record.update(study(song, engine, lock))
        except (ValueError, OSError, subprocess.SubprocessError) as exc:  # the song can be written without it
            print("声音风格：没能分析原曲。", exc, flush=True)
    if not record.get("told"):
        record["gender"] = gender(record.get("caption"), record["range"], "歌手" not in name)
    save(key, record)
    return record


def study(song, engine, lock):
    for key, record in _all().items():  # another singer of the same song
        if record.get("caption") and digest_of(key) == song.name:
            return {k: record.get(k) for k in ("caption", "bpm", "keyscale", "timesignature")}
    return _study(song, engine, lock)


def _study(song, engine, lock):
    """Caption, speed, key and metre of a song; an analysis the user already made is used again."""
    for path in (DATA_DIR / "analyses").glob("*.json"):
        old = json.loads(path.read_text(encoding="utf8"))
        if old.get("sha256") == song.name and old.get("ace", {}).get("caption"):
            ace, measured = old["ace"], old.get("measured", {})
            break
    else:
        from acestep.inference import understand_music
        from .reference import measure
        with lock(), tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "song.wav"
            subprocess.run([FFMPEG, "-v", "error", "-i", str(song), "-vn", "-ar", "48000", "-ac", "2", str(wav)], check=True)
            codes = engine.dit.convert_src_audio_to_codes(str(wav))
            if not codes.startswith("<|audio_code_"):
                raise ValueError("无法分析这首原曲的风格。")
            jobs.checkpoint()
            with jobs.interruptible(engine.llm.llm):
                r = understand_music(engine.llm, codes, temperature=0.3)
            jobs.checkpoint()
        ace = {k: getattr(r, k, None) for k in ("caption", "bpm", "keyscale", "timesignature")}
        measured = measure(song, r.bpm)
    metre = str(ace.get("timesignature") or "").split("/")[0]
    return dict(caption=(ace.get("caption") or "").strip(), bpm=measured.get("bpm") or ace.get("bpm"),
                keyscale=ace.get("keyscale") or "", timesignature=metre if metre in ("2", "3", "4", "6") else "")


def groups(text):
    return {g for g, pattern in GENRES.items() if re.search(pattern, text or "", re.I)}


def solo(text, who):
    """The text without another kind of singer than the chosen voice."""
    if not who:
        return text
    other, kind = ("male", "female") if who == "female" else ("female", "male")
    text = re.sub(rf"\b{other}\b", kind, text, flags=re.I)
    return re.sub(r"\bduet\b", "solo", text, flags=re.I)


def opening(text, n=2):
    return " ".join(re.split(r"(?<=[.!?。])\s*", text.strip())[:n]).strip()


def note(midi):
    return "C C# D D# E F F# G G# A A# B".split()[midi % 12] + str(midi // 12 - 1)


def about(record):
    """One line in Chinese for the page."""
    key = re.sub("minor", "小调", re.sub("major", "大调", record.get("keyscale") or "")).replace(" ", " ")
    parts = [{"female": "女声", "male": "男声"}.get(record.get("gender")), f"{record['bpm']} BPM" if record.get("bpm") else "", key,
             "音域 {}–{}".format(*(note(record["range"][i]) for i in (0, 2))) if record.get("range") else ""]
    return " · ".join(p for p in parts if p)


def line(name, record):
    """The words that go into the prompt box when a voice is chosen, or "" when nothing is known."""
    text = record.get("caption") or ""
    found = [next((zh for pattern, zh in row if re.search(pattern, text, re.I)), None) for row in WORDS]
    parts = ["、".join(w for w in found if w), about(dict(record, range=None))]
    parts = "；".join(p for p in parts if p).replace(" · ", "；")
    return f"原曲风格（{re.sub('[（）()]', ' ', name).strip()}）：{parts}" if parts else ""


def split(text):
    """(what the user wrote, the style line in it or None)."""
    found = LINE.search(text or "")
    return (LINE.sub("", text or "").strip(), found.group(0).strip()) if found else ((text or "").strip(), None)


def refill(text, last, new):
    """Prompt box after another voice is chosen. last: the line the program put there; one the user changed is kept."""
    text = text or ""
    if last and last in text:
        text = text.replace("\n" + last, "").replace(last, "")
    elif LINE.search(text):
        return text, ""
    return (text.rstrip() + ("\n" if text.strip() else "") + new if new else text), new


def settle(text, name, record, mode):
    """(words of the user, mode, changed style or None) from a prompt box."""
    wish, had = split(text)
    if had is None:
        return wish, OFF, None
    return wish, mode, None if had == line(name, record) else had.split("：", 1)[1]


def combine(record, caption, bpm, wish, mode=ASK, taste=None):
    """What to tell the composer. wish: the words of the user, not those the program wrote.

    Returns caption, bpm, options for the engine and a line that says what was done. The wish of the user goes first,
    the original fills what was left open, and the kind of singer always follows the voice.
    """
    who = record.get("gender")
    original = (taste or "").strip() or record.get("caption") or ""
    speed = re.search(r"(\d{2,3})\s*BPM", taste or "", re.I)
    if taste:  # the user changed the line in the prompt box: only what stands there counts
        record = dict(record, keyscale="", bpm=int(speed[1]) if speed else None)
    said = []
    if who and re.search(r"男声|男主唱|男歌手|\bmale\b" if who == "female" else r"女声|女主唱|女歌手|\bfemale\b", wish or "", re.I):
        said.append(f"你写的是{'男' if who == 'female' else '女'}声，所选声音是{'女' if who == 'female' else '男'}声，按所选声音来唱")
    options = dict(use_cot_caption=False, use_cot_language=False)  # the composer would write its own style and singer
    if original and mode != OFF:
        mine, theirs = groups(wish), groups(opening(original, 1)) or groups(original)
        if mode == ASK and mine and theirs and not mine & theirs:
            raise Clash(f"你写的风格（{'、'.join(sorted(mine))}）和所选声音的原曲风格（{'、'.join(sorted(theirs))}）差别很大。"
                        f"请在「高级选项」的「和原曲风格冲突时」里选「{MINE}」「{SONG}」或「{MIX}」，然后再点一次。")
        stated = bool(mine or re.search(OTHER, wish or "", re.I))
        plain = mode == SONG or mode == ASK and not stated
        if plain:
            mood = ", ".join(dict.fromkeys(v for k, v in MOODS.items() if k in (wish or "")))
            caption = original + (f" The mood of this song is {mood}." if mood else "")
            said.append("用了原曲的风格" + ("，情绪按你写的" if mood else ""))
            if record.get("keyscale"):
                options.update(keyscale=record["keyscale"], use_cot_metas=False)
                if record.get("timesignature"):
                    options["timesignature"] = record["timesignature"]
        elif mode != MINE:
            caption = f"{caption.strip()} Coloured by this style: {opening(original)}"
            said.append("以你写的风格为主，加入原曲的特点")
        else:
            said.append("风格按你写的")
        if record.get("bpm") and mode != MINE and not re.search(SPEED, wish or "", re.I):
            old, bpm = bpm, round(record["bpm"]) if plain or not bpm else round((bpm + record["bpm"]) / 2)
            if old and old != bpm:
                said.append(f"速度 {bpm} BPM")
    if who:
        middle = (record.get("range") or [0, 0, 0])[1]
        height = "" if not middle else "high" if middle >= (66 if who == "female" else 57) else "low" if middle < (59 if who == "female" else 48) else "mid"
        caption = f"Solo {who} lead vocal{', ' + height + ' register' if height else ''}. {solo(caption or '', who)}"
    return caption, bpm, options, "；".join(said)
