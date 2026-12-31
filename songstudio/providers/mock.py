"""模拟实现：不用显卡和模型，几秒内写出真的 mp3，好让界面、流程和存盘能完整跑一遍。

声音只是单音，用来测流程，不能用来判断好不好听。
fail 填上文字，下一次调用就按那句话失败，用来测出错的情形；calls 记下调用过什么。
"""
import contextlib
import random
import subprocess
from pathlib import Path
from uuid import uuid4

from .. import direct, jobs, records
from ..config import CFG, OUT_DIR
from ..gpu import GPU_LOCK
from ..util import FFMPEG
from .base import STEMS, ProviderError


def tone(out, seconds, hertz):
    """seconds 秒的单音；做好了才放到 out。"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{uuid4().hex}{out.suffix}")
    try:
        subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={hertz}:sample_rate=44100:duration={seconds}",
                        "-af", "volume=2", "-ac", "2", str(tmp)], check=True, capture_output=True)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def length(path):
    import soundfile as sf
    try:
        return sf.info(str(path)).duration
    except (RuntimeError, OSError) as exc:
        raise ProviderError(f"打不开这个音频：{Path(path).name}") from exc


class Mock:
    name = "mock"

    def __init__(self):
        self.fail, self.calls = "", []

    def missing(self):
        return []

    def called(self, what, **about):
        jobs.checkpoint()
        self.calls.append((what, about))
        if self.fail:
            text, self.fail = self.fail, ""
            raise ProviderError(text)


class MockMusic(Mock):
    ready = False

    def load(self):
        self.ready = True

    def _make(self, what, caption, lyrics, bpm, seconds, lang, seed, folder):
        with GPU_LOCK:
            self.called(what, caption=caption, lyrics=lyrics, bpm=bpm, seconds=seconds, lang=lang, seed=seed)
            seed = random.randrange(2**31) if seed is None else int(seed)
            path = tone(folder / f"{uuid4().hex}.mp3", float(seconds), 220 + seed % 440)
        records.write(path, records.new(kind="预览" if what == "preview" else "AI 原唱", caption=caption, lyrics=lyrics, bpm=bpm,
                                        duration=seconds, language=lang, seed=seed, model="mock", music_lm="mock"))
        rows = [r.strip() for r in (lyrics or "").splitlines() if r.strip() and not r.strip().startswith("[")]
        if rows:
            at = [i * float(seconds) / len(rows) for i in range(len(rows))]
            records.save_lrc(path, "\n".join(f"[{int(t // 60):02d}:{t % 60:05.2f}]{r}" for t, r in zip(at, rows)))
        return dict(path=str(path), seed=seed, reference_lrc="")

    def generate(self, caption, lyrics, bpm, duration, lang, seed=None, reference_opts=None):
        return self._make("generate", caption, lyrics, bpm, duration, lang, seed, OUT_DIR)

    def preview(self, caption, lyrics, bpm, lang, seed=None, reference_opts=None):
        return self._make("preview", caption, lyrics, bpm, CFG["generation"].get("preview_seconds", 30), lang, seed, OUT_DIR / "preview")

    def polish(self, audio, caption, lyrics, bpm, lang, reference):
        return self._make("polish", caption, lyrics, bpm, length(audio), lang, None, OUT_DIR)

    def encode(self, wav):
        self.called("encode", wav=str(wav))
        return "<|audio_code_1|>"

    def describe(self, codes):
        self.called("describe", codes=codes)
        return dict(success=True, caption="mock pop, piano", bpm=100, duration=30., keyscale="C major", language="zh", timesignature="4", lyrics="")

    def write_lyrics_builtin(self, query, lang):
        self.called("write_lyrics", query=query, lang=lang)
        return dict(caption="mock pop, piano", bpm=100, lyrics="[Verse]\n清早推开一扇小窗\n看见街角亮起阳光\n[Chorus]\n我们慢慢往前走\n把这首歌轻轻唱")

    def trim(self):
        pass

    @contextlib.contextmanager
    def lm_parked(self):
        yield


class MockVoice(Mock):
    def convert(self, song, reference, out, shift=0):
        self.called("convert", song=str(song), reference=str(reference), shift=shift)
        if not Path(reference).is_file():
            raise ProviderError("找不到参考录音。")
        tone(out, length(song), round(330 * 2 ** (shift / 12)))


class MockStems(Mock):
    def separate(self, source, folder):
        self.called("separate", source=str(source))
        seconds = length(source)
        for i, k in enumerate(STEMS):
            tone(Path(folder) / f"{k}.mp3", seconds, 110 * (i + 1))


class MockSinger(Mock):
    def usable(self, lyrics):
        return direct.usable(lyrics)

    def sing(self, make, lyrics, key, sample, middle, gpu, takes, cleaned, tell):
        tell("正在作曲")
        made = make(1)
        with gpu():
            self.called("sing", lyrics=lyrics, key=key)
            tell("用所选声音照谱唱 1/1")
            mix = tone(OUT_DIR / f"{uuid4().hex}.mp3", length(made["path"]), 440)
        return dict(mix=mix, made=made, note="", lost=[])


def demo_voice():
    """模拟模式里没有声音时，放一个，好试换声的流程。"""
    from .. import voice
    if not voice.catalog()["items"]:
        wav = OUT_DIR / "mock-voice.wav"
        tone(wav, 5, 262)
        voice.manage("add", name="模拟声音", audio=str(wav))
        wav.unlink()
