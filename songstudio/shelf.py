"""Put a finished re-sung song into the library of SongMaker, once a person has said that it is good.

    python -m songstudio.shelf <folder of a take> <title> --lyricist <name> [--song <title of the original>] [--vocal best.wav]
"""
import argparse
import json
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from songstudio import library, records, resing

LOUDNESS = -16  # LUFS, as everything else in the library


def mix(vocal, backing, out):
    """Voice and backing as they were in the original, at the loudness of the library."""
    with tempfile.TemporaryDirectory(prefix="shelf-") as tmp:
        wav = f"{tmp}/mix.wav"
        subprocess.run([resing.FFMPEG, "-v", "error", "-y", "-i", str(vocal), "-i", str(backing), "-filter_complex",
                        "[0]aresample=44100,aformat=channel_layouts=stereo[v];[1]aresample=44100[b];[v][b]amix=2:normalize=0:duration=longest",
                        "-c:a", "pcm_f32le", wav], check=True)
        said = subprocess.run([resing.FFMPEG, "-hide_banner", "-i", wav, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        gain = LOUDNESS - float(re.findall(r"I:\s+(-[\d.]+)", said)[-1])
        subprocess.run([resing.FFMPEG, "-v", "error", "-y", "-i", wav, "-af", f"volume={gain:.2f}dB,alimiter=limit=0.95:level=0", "-b:a", "320k", str(out)], check=True)
    return out


def seconds(path):
    import soundfile as sf
    return round(sf.info(str(path)).duration, 2)


def add(folder, title, lyricist, song="", vocal="vocal.wav"):
    """Path of the song in the library. The same take is not added twice."""
    folder = Path(folder).resolve()
    take = json.loads((folder / "take.json").read_text(encoding="utf-8"))
    missing = ["这份成品没有记下做过哪些步骤，请用现在的程序重唱。"] if "left_out" not in take else list(take["left_out"])
    if not (folder / "improve.json").exists():
        missing.append("没有打分和优化。")
    if missing:
        raise ValueError("不能放进作品库：" + "".join(missing))
    mark = resing.digest((folder / vocal).read_bytes())
    for p in library.files():
        if records.read(p).get("resung") == mark:
            return p
    with tempfile.TemporaryDirectory(prefix="shelf-") as tmp:
        made = mix(folder / vocal, take["backing"], Path(tmp) / "song.mp3")
        dst = library.LIBRARY_DIR / f"{library.clean_title(title) or '重唱的歌'}-{datetime.now().strftime('%m%d-%H%M%S')}-混音.mp3"
        about = f"用{f'《{song}》' if song else '原曲'}的曲子和伴奏，词：{lyricist}。人声是 AI 用原唱的音色合成的，不是歌手本人演唱。"
        records.publish(made, dst, title=title, kind="混音", caption=about, lyrics="[Verse 1]\n" + "\n".join(take["lines"]), language="zh",
                        duration=seconds(folder / vocal),
                        voice_name="原曲的嗓音", lyricist=lyricist, synthetic=True, resung=mark)
        records.save_lrc(dst, "\n".join(f"[{int(a) // 60:02d}:{a % 60:05.2f}]{w}" for w, (a, _) in zip(take["lines"], take["times"])))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("title")
    ap.add_argument("--lyricist", required=True)
    ap.add_argument("--song", default="")
    ap.add_argument("--vocal", default="vocal.wav")
    a = ap.parse_args()
    print(add(a.folder, a.title, a.lyricist, a.song, a.vocal))


if __name__ == "__main__":
    main()
