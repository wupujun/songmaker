"""How much of a voice stem does not belong to the pitch of the singer: other voices sung on top of each other.

usage: layers.py <vocals.wav> <curve.json> <out.json>     out: {"layered": share, 0 to 1}

Measured on 70 stems: one singer .002 to .02, songs with a choir or a second voice .05 to .2. A melody cannot be taken from such a
recording, and what is left of the other voices goes on singing the old words behind the new ones.
"""
import json
import sys
from pathlib import Path
import numpy as np

SIZE = 8192


def layered(wav, sr, f0):
    """wav: mono; f0: cents 50 times a second, 0 without pitch. The median share off the harmonics while a note is held."""
    import librosa
    f0 = np.asarray(f0, float)
    power = np.abs(librosa.stft(wav, n_fft=SIZE, hop_length=sr // 50)) ** 2
    lo, hi, share = int(150 / sr * SIZE), int(2500 / sr * SIZE), []
    for i in range(3, min(power.shape[1], len(f0)) - 3, 2):
        near = f0[i - 3:i + 4]
        if near.min() <= 0 or np.ptp(near) >= 60:
            continue
        off = np.zeros(power.shape[0], bool)
        off[lo:hi] = True
        for k in np.round(440 * 2 ** ((f0[i] - 6900) / 1200) / sr * SIZE * np.arange(1, 40)).astype(int):
            off[max(0, k - 4):k + 5] = False
        share.append(power[off, i].sum() / (power[lo:hi, i].sum() + 1e-12))
    return float(np.median(share)) if len(share) > 20 else 0.


if __name__ == "__main__":
    import soundfile as sf
    x, rate = sf.read(sys.argv[1], dtype="float32", always_2d=True)
    Path(sys.argv[3]).write_text(json.dumps(dict(layered=round(layered(x.mean(1), rate, json.loads(Path(sys.argv[2]).read_text())["f0"]), 4))))
