"""Who sings when: 5 s windows of the whole vocal stem grouped by voice. Voice 1 is the one that sings most.

usage: voices.py model_folder vocals.wav out.json   (the first argument is not used; it keeps the calls alike)
"""
import json
import sys
from pathlib import Path
import numpy as np

STEP, SAME = 5., .5  # seconds; voices closer than this cosine distance are one singer


def group(marks, same=SAME):
    """Voice number per window, numbered by how much each sings. marks: unit vectors."""
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(marks) < 2:
        return [1] * len(marks)
    raw = fcluster(linkage(np.array(marks), "average", metric="cosine"), same, "distance")
    order = sorted(set(raw), key=lambda k: -(raw == k).sum())
    return [order.index(k) + 1 for k in raw]


if __name__ == "__main__":
    import librosa
    import align_core as core
    from voice_quality import Speaker
    wav, sr = librosa.load(sys.argv[2], sr=24000)
    voiced, who = core.voiced_mask(wav, sr), Speaker()
    rate = len(voiced) / (len(wav) / sr)
    at = [a for a in np.arange(0, len(wav) / sr - STEP, STEP) if voiced[int(a * rate):int((a + STEP) * rate)].mean() >= .5]
    found = group([who(wav[int(a * sr):int((a + STEP) * sr)], sr) for a in at])
    Path(sys.argv[3]).write_text(json.dumps([[float(a), k] for a, k in zip(at, found)]))
    print("歌手", {k: f"{found.count(k) * STEP:.0f} 秒" for k in sorted(set(found)) if found.count(k) > 1})
