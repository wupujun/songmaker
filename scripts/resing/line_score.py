"""Transcribe notes per sung line with ROSVOT, using the aligned characters as word boundaries.

Run inside the SoulX-Singer source folder with the Seed-VC environment and
PYTHONPATH=.:../deps:../rosdeps:../pydeps
"""
import os
from multiprocessing import get_context
import librosa
import numpy as np

ROOT = "pretrained_models/SoulX-Singer-Preprocess/rosvot/"
SR = 24000
LIMIT = 4000 * 128 / SR  # ROSVOT accepts at most 4000 frames


def chunks(lines, chars, duration, context=.25):
    """One window per line, with a little silence either side; lines never share audio."""
    out, i = [], 0
    for n, phrases in enumerate(lines):
        k = len("".join(phrases))
        row = chars[i:i + k]
        before = chars[i - 1]["end"] if i else 0.
        after = chars[i + k]["start"] if i + k < len(chars) else duration
        lo = max(before, row[0]["start"] - context, 0.)
        hi = min(after, row[-1]["end"] + context, duration)
        if hi - lo > LIMIT:
            raise ValueError(f"第 {n + 1} 句长 {hi - lo:.1f} 秒，超过扒谱上限 {LIMIT:.1f} 秒。")
        words, t = [], lo
        for j, c in enumerate(row, i):
            if c["start"] - t > .021:
                words.append((None, t, c["start"]))
                t = c["start"]
            words.append((j, t, c["end"]))
            t = c["end"]
        if hi - t > .021:
            words.append((None, t, hi))
        out.append(dict(line=n, lo=lo, hi=hi, words=words))
        i += k
    return out


def _start(threads, wav):
    global hp, models, audio
    import torch
    from preprocess.tools.note_transcription.model import load_rosvot_models
    torch.set_num_threads(threads)
    hp, models = load_rosvot_models(ROOT + "rosvot/model.pt", wbd_ckpt=ROOT + "rwbd/model.pt", device="cpu", thr=.65)
    audio = librosa.load(wav, sr=SR)[0]


def _line(c):
    import torch
    from preprocess.tools.note_transcription.model import infer_sample
    a = audio[round(c["lo"] * SR):round(c["hi"] * SR)]
    a = a * .85 / max(abs(a).max(), 1e-6)
    r = infer_sample(dict(item_name="line", wav_fn=a, word_durs=[e - s for _, s, e in c["words"]]),
                     hp, models, torch.device("cpu"), apply_rwbd=False)
    f0 = models["pe"].get_pitch_batch(torch.from_numpy(a)[None], sample_rate=SR, hop_size=128,
                                      lengths=[len(a) // 128], fmax=hp["f0_max"], fmin=hp["f0_min"])[0][0]
    def heard(a, b):
        """Median sung pitch (MIDI) and voiced seconds between two times."""
        seg = np.asarray(f0[int((a - c["lo"]) * SR / 128):int((b - c["lo"]) * SR / 128)])
        seg = seg[seg > 0]
        return (float(np.median(69 + 12 * np.log2(seg / 440))) if len(seg) else None), len(seg) * 128 / SR
    out, t = [], c["lo"]
    # Assign by time: ROSVOT's note2words is wrong for the middle notes of a character with three or more.
    for d, midi in zip(r["note_durs"], r["pitches"]):
        j = next((k for k, s, e in c["words"] if s <= t + d / 2 < e), None)
        if midi and j is not None:
            sung, v = heard(t, t + d)
            out.append(dict(char=j, start=round(t, 4), end=round(t + d, 4), midi=int(midi), sung=sung,
                            voiced=round(v / max(d, 1e-6), 2)))
        t += d
    # Very short syllables sometimes get no note; offer the measured pitch for them.
    spare = []
    for k, s, e in c["words"]:
        if k is not None and all(n["char"] != k for n in out):
            sung, v = heard(s, e)
            if v >= .04:
                spare.append(dict(char=k, start=round(s, 4), end=round(e, 4), midi=round(sung), sung=sung,
                                  voiced=round(v / (e - s), 2), measured=True))
    return out, spare


def snap(notes, least=.6, most=5):
    """Notes with the measured pitch where the transcriber is off by more than a semitone."""
    return [dict(n, midi=round(n["sung"]), measured=True)
            if n["sung"] and n["voiced"] >= least and 1 < abs(n["midi"] - n["sung"]) <= most else n for n in notes]


def transcribe(lines, chars, wav, only=None, workers=4, threads=5):
    """Notes per character, and measured stand-ins for characters without any; only limits the lines."""
    workers = min(workers, int(os.environ.get("LINE_WORKERS", 4)))  # each holds up to 2.8 GB
    with get_context("spawn").Pool(workers, _start, (threads, str(wav))) as pool:
        todo = [c for c in chunks(lines, chars, librosa.get_duration(path=wav)) if only is None or c["line"] in only]
        rows = pool.map(_line, todo, chunksize=1)
    notes, spare = [[] for _ in chars], [[] for _ in chars]
    for row in rows:
        for part, dest in zip(row, (notes, spare)):
            for n in part:
                dest[n.pop("char")].append(n)
    return notes, spare
