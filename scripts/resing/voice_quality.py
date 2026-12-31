"""How much a clip sounds like a singer, and how clean it is. Used to pick the voice prompt and to check results.

Needs the Seed-VC environment; the speaker model (CAM++) comes from the Seed-VC checkpoints.
"""
import os
import sys
from pathlib import Path
import librosa
import numpy as np

SEEDVC = Path(os.environ.get("SEEDVC_DIR") or Path.home() / "seed-vc")


class Speaker:
    def __init__(self, root=SEEDVC):
        import torch
        sys.path.append(str(root))
        from modules.campplus.DTDNN import CAMPPlus
        found = sorted(Path(root).glob("**/campplus_cn_common.bin"))
        if not found:
            raise ValueError("缺少歌手识别模型 campplus_cn_common.bin。")
        self.net = CAMPPlus(feat_dim=80, embedding_size=192)
        self.net.load_state_dict(torch.load(found[0], map_location="cpu", weights_only=True))
        self.net.eval()

    def __call__(self, x, sr):
        import torch
        import torchaudio.compliance.kaldi as kaldi
        x = librosa.resample(x, orig_sr=sr, target_sr=16000).astype("float32")
        f = kaldi.fbank(torch.from_numpy(x)[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        with torch.no_grad():
            e = self.net((f - f.mean(0))[None])[0].numpy()
        return e / np.linalg.norm(e)


def clean(x, sr):
    """Median harmonic-to-noise ratio in dB of the sounding frames; roughness and residue lower it."""
    n = round(sr * .05)
    if len(x) < n:
        return 0.
    f = np.lib.stride_tricks.sliding_window_view(x, n)[::round(sr * .02)]
    e = (f ** 2).mean(1)
    f = f[e > max(e.max() * 1e-3, 1e-10)]
    if not len(f):
        return 0.
    f = f[::max(1, len(f) // 3000)]  # a whole song needs no more frames, only more memory
    w, size, lags = np.hanning(n), 2 ** int(np.ceil(np.log2(2 * n))), slice(round(sr / 800), round(sr / 60))
    s = np.fft.irfft(abs(np.fft.rfft(f * w, size)) ** 2)
    ref = np.fft.irfft(abs(np.fft.rfft(w, size)) ** 2)
    r = (s[:, lags] / s[:, :1] / (ref[lags] / ref[0])).max(1).clip(1e-4, .9999)
    return float(np.median(10 * np.log10(r / (1 - r))))


def best_prompt(rows, whole):
    """Index of the row to imitate. rows: [(similarity to the whole vocal, cleanliness dB)].

    Likeness decides; clips clearly dirtier than the song as a whole lose .01 per dB.
    """
    return max(range(len(rows)), key=lambda i: rows[i][0] - .01 * max(0., whole - rows[i][1]))
