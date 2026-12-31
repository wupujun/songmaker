"""Write down the words of a separated vocal stem with Qwen3-ASR, one sung phrase per row.

Runs in the ACE-Step environment with PYTHONPATH=data/models/asr/pydeps, on one graphics card.
A row [原声] marks singing that could not be written down as Chinese; it stays in the original voice.
"""
import argparse
import json
import re
import time
from pathlib import Path
import numpy as np

SR = 16000
SIGH = re.compile(r"[嗯啊哦噢喔呜呃唉哎诶哈嘿呵呀哟唔嘶]+")  # a breath or humming, not a lyric


def cut(voiced, hop=.01, long=22., short=8.):
    """Stretches of voice, (start, end), of up to about `long` seconds; cut only where nobody sings."""
    from align_core import runs
    out = []
    for a, b in runs(voiced, hop):
        if b - a <= .15:
            continue
        if out and ((a - out[-1][1] < .6 and b - out[-1][0] < long) or (a - out[-1][1] < 2 and b - out[-1][0] < short)):
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(max(0., a - .2), b + .2) for a, b in out]


def rows(text, seconds, most=14, fastest=7.):
    """Phrases of one stretch. Invented text (faster than anyone sings) and other scripts become [原声]."""
    if len(re.findall(r"[一-鿿]", text)) > fastest * seconds:
        return ["[原声]"]
    out = []

    def fits(a, b):
        return a != "[原声]" and len(a.replace(" ", "")) + len(b) <= most
    for part in re.split(r"[，。！？、；：,.!?;:\s…—~～]+", text):
        if SIGH.fullmatch(part) or re.search(r"[^\W_]", re.sub(r"[一-鿿]", "", part)):
            if not out or out[-1] != "[原声]":
                out.append("[原声]")
        elif part := re.sub(r"[^一-鿿]", "", part):
            if out and len(out[-1]) <= 4 and fits(out[-1], part):  # a short phrase belongs to the next one
                out[-1] += " " + part
            else:
                out.append(part)
    if len(out) > 1 and len(out[-1]) <= 4 and out[-1] != "[原声]" and fits(out[-2], out[-1]):
        out[-2:] = [out[-2] + " " + out[-1]]
    return out


if __name__ == "__main__":
    import librosa
    import torch
    from align_core import voiced_mask
    from qwen_asr import Qwen3ASRModel
    ap = argparse.ArgumentParser()
    for name in ("model", "vocals", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--windows", type=json.loads, help="only these stretches: [[start, end], …]")
    ap.add_argument("--language", default="Chinese")
    a = ap.parse_args()
    t = time.time()
    wav = librosa.load(a.vocals, sr=SR, mono=True)[0]
    windows = a.windows or cut(voiced_mask(wav, SR))
    if not windows:
        raise ValueError("没有听到人声。")
    model = Qwen3ASRModel.from_pretrained(str(a.model), dtype=torch.bfloat16, device_map="cuda:0",
                                          max_inference_batch_size=8, max_new_tokens=256)
    print(f"听写模型加载 {time.time() - t:.1f} 秒", flush=True)
    t = time.time()
    heard = model.transcribe([(wav[round(x * SR):round(y * SR)], SR) for x, y in windows], language=a.language)
    print(f"听写 {len(windows)} 段 {time.time() - t:.1f} 秒，显存 {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    a.out.write_text(json.dumps([dict(start=round(float(x), 2), end=round(float(y), 2), rows=rows(h.text, y - x) if a.language == "Chinese" else [h.text])
                                 for (x, y), h in zip(windows, heard)], ensure_ascii=False), encoding="utf-8")
