"""用所选声音唱新歌：定风格，照谱唱，按需要美化。"""
from pathlib import Path

from .. import direct, records, voice, voice_style
from ..util import with_ticker
from .studio import WorkflowError


def pick_voice(key):
    """(编号, 名称, 录音)。"""
    try:
        return voice.select(key)
    except ValueError as exc:
        raise WorkflowError(str(exc)) from None


def in_style(studio, key, caption, bpm, text, manner, ref=None):
    """Caption, speed and engine options that fit the chosen voice. text: the prompt box with the style line in it."""
    try:
        record = voice_style.ensure(key, studio.engine, studio.lock) if voice_style.split(text)[1] else voice_style.read(key)
        wish, manner, taste = voice_style.settle(text, voice.catalog()["items"].get(key, ""), record, manner)
        if ref:  # a reference song has already set the style
            manner = voice_style.OFF
        return voice_style.combine(record, voice_style.split(caption)[0], bpm, wish, manner, taste)
    except voice_style.Clash as exc:
        raise WorkflowError(str(exc), sticky=True) from None


def sung_by(studio, make, words, caption, bpm, lang, key, name, reference, takes, denoise, polish, t0):
    """Texts on the progress, then {path, seed, note, guide}: a new song sung by the chosen voice from its score."""
    now = [""]

    def work():
        middle = (voice_style.read(key).get("range") or [0, 0, 0])[1]
        try:
            got = studio.singer.sing(make, words, key, reference, middle, lambda: studio.room(3300), takes, denoise, lambda text: now.__setitem__(0, text))
        except ValueError as exc:
            raise WorkflowError(str(exc), sticky=True) from None
        path = got["mix"]
        if polish:
            now[0] = "轻度美化"
            path = Path(studio.engine.polish(path, caption, words, bpm, lang, reference)["path"])
        records.write(path, records.read(got["made"]["path"]))
        return dict(path=str(path), seed=got["made"]["seed"], note=got["note"], guide=got["made"]["path"])
    for x in with_ticker(work, f"「{name}」", 60 if takes == direct.TAKES else 240, t0):
        yield f"{x} {now[0]}" if isinstance(x, str) else x
