"""Usual pitch of a voice sample. usage: voice_range.py sample.wav out.json"""
import json
import sys
from pathlib import Path
import librosa
import numpy as np

y, sr = librosa.load(sys.argv[1], sr=16000, mono=True, duration=25)
f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=900, sr=sr, frame_length=1024, hop_length=320)
if not voiced.any():
    raise ValueError("声音样本里没有听到人声。")
midi = 69 + 12 * np.log2(f0[voiced] / 440)
Path(sys.argv[2]).write_text(json.dumps(dict(midi=float(np.median(midi)), range=[round(float(x)) for x in np.percentile(midi, [10, 50, 90])])))
