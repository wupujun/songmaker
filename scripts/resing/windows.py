"""How clean the voice is, per 10 s of the vocal stem: layered or wet passages make a poor preview and reference.

usage: windows.py model_folder vocals.wav out.json   (the first argument is not used; it keeps the calls alike)
Rows {a: start, c: how clearly one pitch repeats, w: log of side over middle: harmonies and reverb are wide}.
"""
import json
import sys
from pathlib import Path
import numpy as np

SIZE, STEP = 10., 5.


def clarity(x, sr, low=80, high=700):
    """Median strength of the pitch period in 60 ms frames that have a voice."""
    n = int(.06 * sr)
    frames = x[:len(x) // n * n].reshape(-1, n)
    level = np.sqrt((frames ** 2).mean(1))
    frames = frames[level > .15 * np.percentile(level, 95)] if len(level) else frames
    if len(frames) < 10:
        return 0.
    frames = (frames - frames.mean(1, keepdims=True)) * np.hanning(n)
    spread = np.fft.irfft(abs(np.fft.rfft(frames, 2 * n)) ** 2)[:, :n]
    window = np.fft.irfft(abs(np.fft.rfft(np.hanning(n), 2 * n)) ** 2)[:n]
    lag = slice(int(sr / high), int(sr / low))
    return float(np.median((spread[:, lag] / spread[:, :1] / (window[lag] / window[0])).max(1)))


def width(x):
    """log10 of side over middle energy; 0 for a mono file."""
    if x.shape[1] < 2:
        return 0.
    mid, side = x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]
    return float(np.log10((side ** 2).sum() + 1e-9) - np.log10((mid ** 2).sum() + 1e-9))


if __name__ == "__main__":
    import soundfile as sf
    x, sr = sf.read(sys.argv[2], always_2d=True, dtype="float32")
    rows = []
    for a in np.arange(0, len(x) / sr - SIZE, STEP):
        part = x[int(a * sr):int((a + SIZE) * sr)]
        c = clarity(part.mean(1)[::2], sr // 2)
        if c:
            rows.append(dict(a=float(a), c=c, w=width(part)))
    Path(sys.argv[3]).write_text(json.dumps(rows))
