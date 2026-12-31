"""How a stem was sung, 50 times a second: pitch in cents (0 without pitch) and loudness in dB.

usage: voice_curve.py <vocals.wav> <out.json>
"""
import json
import sys
from pathlib import Path
import librosa
import score_style as style

wav = librosa.load(sys.argv[1], sr=24000)[0]
Path(sys.argv[2]).write_text(json.dumps(dict(f0=[int(round(float(x))) for x in style.ears()(wav)],
                                             db=[round(float(x), 1) for x in style.level(wav, 24000)])))
