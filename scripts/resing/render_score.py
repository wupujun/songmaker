"""Render one part of a checked timeline with SoulX-Singer.

Run inside the SoulX-Singer source folder. Segments are saved one by one and overlap; check_song.py joins them.
"""
import argparse
import json
import time
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from score_meta import known_reading, nudge, segments
from voice_quality import Speaker, best_prompt, clean

PROMPT_RMS = .195  # level of the prompt in the accepted 60 s test

ap = argparse.ArgumentParser()
ap.add_argument("timeline", type=Path)
ap.add_argument("vocals", type=Path, help="separated stem the timeline came from; also the voice prompt")
ap.add_argument("out", type=Path)
ap.add_argument("--part", type=int, required=True)
ap.add_argument("--parts", type=int, default=4)
ap.add_argument("--voice", type=Path, help="timeline of the words the stem really sings, when the lyrics are new")
ap.add_argument("--prompt", type=Path, help="folder with prompt.wav and prompt.json of another singer; skips choosing a passage")
ap.add_argument("--nudge", type=Path, help="JSON {character index: seconds}: move these note starts")
ap.add_argument("--seed", type=int, default=1267)
ap.add_argument("--guidance", type=float, help="how strongly the words and notes are pressed on the singing; less sounds more like a person, too little is unclear")
ap.add_argument("--only", type=json.loads, help="indexes of the segments to sing; the others stay as they were sung")
ap.add_argument("--also", type=json.loads, default=[], help="[[folder, seed]]: sing the segments of --only there too, the folders being copies of `out`")
ap.add_argument("--curve", type=Path, help="JSON list, pitch in Hz 50 times a second of the timeline, null where unknown: "
                "segments whose pitch is known follow it, slides and vibrato included")
ap.add_argument("--check", action="store_true", help="write metadata only")
a = ap.parse_args()
phones = set(json.loads(Path("soulxsinger/utils/phoneme/phone_set.json").read_text(encoding="utf-8")))


def load(path, moves=None, inner=True):
    """Score segments of a checked timeline, with readings the model can sing."""
    from pypinyin import Style, lazy_pinyin
    song, swapped = json.loads(path.read_text(encoding="utf-8")), {}
    for c in (c for x in song["lines"] for c in x["chars"]):
        own = lazy_pinyin(c["text"], style=Style.TONE3, neutral_tone_with_five=True)[0]
        r = known_reading(c["pinyin"], own, phones)
        if not r:
            raise SystemExit(f"合成模型不认识“{c['text']}”的读音 {c['pinyin']}。")
        if r != c["pinyin"]:
            swapped[c["text"] + c["pinyin"]] = r
            c["pinyin"] = r
    if swapped:
        print("换用模型支持的声调", swapped, flush=True)
    if moves:
        chars = iter(nudge([c for x in song["lines"] for c in x["chars"]], moves))
        for x in song["lines"]:
            x["chars"] = [next(chars) for _ in x["chars"]]
    return segments(song, sf.info(a.vocals).duration, inner=inner)


moves = {int(k): v for k, v in json.loads(a.nudge.read_text()).items()} if a.nudge else None
meta = load(a.timeline, moves)
if a.only is not None and (a.out / "part1/score.json").exists():  # a song made before lines were cut inside keeps its segments
    old = json.loads((a.out / "part1/score.json").read_text(encoding="utf-8"))
    if a.parts == 1 and len(old) != len(meta) or any(abs(x - y) >= .25 for m, n in zip(old, meta) for x, y in zip(m["core"], n["core"])):
        meta = load(a.timeline, moves, inner=False)
total = sum(m["time"][1] - m["time"][0] for m in meta)
part, seen = [], 0
for m in meta:
    if min(a.parts - 1, int(seen / total * a.parts)) == a.part - 1:
        part.append(m)
    seen += m["time"][1] - m["time"][0]
folder = a.out / f"part{a.part}"
folder.mkdir(parents=True, exist_ok=True)
seg = {m["index"]: folder / f"seg{int(m['index']):03}.wav" for m in part}
if (folder / "score.json").exists():  # keep what was sung from the same score, sing the rest again
    before = json.loads((folder / "score.json").read_text(encoding="utf-8"))
    if a.only is not None:
        same = len(before) == len(part) and all(abs(x - y) < .25 for m, n in zip(before, part) for x, y in zip(m["core"], n["core"]))
        if same:  # a kept segment may have been sung with corrected starts, so its own score stays with it
            part = [n if n["index"] in a.only else m for m, n in zip(before, part)]
        for m in part:
            if m["index"] in a.only or not same:
                seg[m["index"]].unlink(missing_ok=True)
    for m in before:
        if m not in part and m["index"] in seg:
            seg[m["index"]].unlink(missing_ok=True)
(folder / "score.json").write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"第 {a.part}/{a.parts} 段：{len(part)} 小段，{part[0]['time'][0] / 1000:.1f}–{part[-1]['time'][1] / 1000:.1f} 秒",
      [round((m["time"][1] - m["time"][0]) / 1000, 1) for m in part], flush=True)
if a.check:
    raise SystemExit
if a.prompt:
    wav, sr = librosa.load(a.prompt / "prompt.wav", sr=24000)
    voice = json.loads((a.prompt / "prompt.json").read_text(encoding="utf-8"))[0]
    print("用给定的音色参考", flush=True)
else:
    # Voice prompt: the part of the original stem that is most typical of the singer and clean, with its own score.
    sung = load(a.voice) if a.voice else meta
    fit = next((v for a, b in ((6000, 12500), (4000, 16000)) if (v := [m for m in sung if a <= m["time"][1] - m["time"][0] <= b])), None)
    if not fit:
        raise SystemExit("找不到 4 到 16 秒的连续演唱作音色参考。")
    stem = librosa.load(a.vocals, sr=24000)[0]

    def cut(lo, hi):
        return stem[round(lo * 24000):round(hi * 24000)]

    who, whole = Speaker(), np.concatenate([cut(*m["core"]) for m in sung])
    typical = who(whole, 24000)
    rows = [(float(who(x, 24000) @ typical), clean(x, 24000)) for x in (cut(*(t / 1000 for t in m["time"])) for m in fit)]
    pick = best_prompt(rows, clean(whole, 24000))
    voice = dict(fit[pick])
    lo, hi = (x / 1000 for x in voice["time"])
    print(f"音色参考 {lo:.1f}–{hi:.1f} 秒，相似度 {rows[pick][0]:.2f}，干净程度 {rows[pick][1]:.1f} dB", flush=True)
    wav = cut(lo, hi)
    wav = wav * min(PROMPT_RMS / np.sqrt(np.mean(wav ** 2)), .98 / abs(wav).max())
    voice["time"] = [0, round((hi - lo) * 1000)]
sf.write(folder / "prompt.wav", wav, 24000)
(folder / "prompt.json").write_text(json.dumps([voice], ensure_ascii=False), encoding="utf-8")
import torch
from soulxsinger.models.soulxsinger import SoulXSinger
from soulxsinger.utils.data_processor import DataProcessor
from omegaconf import OmegaConf
t = time.time()
cfg = OmegaConf.load("config.yaml")
# Same model as cli.inference.build_model in half precision, but the checkpoint stays on disk and
# the full-precision copy never reaches the graphics card.
model = SoulXSinger(cfg)
model.load_state_dict(torch.load("model.pt", weights_only=False, map_location="cpu", mmap=True)["state_dict"])
model.half()
model.mel.float()
model.eval().to("cuda")
print(f"载入 {time.time() - t:.1f} 秒", flush=True)
data = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                     phoneset_path="soulxsinger/utils/phoneme/phone_set.json", device="cuda")
curve = json.loads(a.curve.read_text()) if a.curve else []


def bent(m):
    """The pitch of a segment as the model reads it; None when part of it is unknown."""
    lo, hi = (round(t * 50) for t in m["core"])
    if not curve or None in curve[lo:hi] or hi > len(curve):
        return None
    lo, hi = (round(t / 20) for t in m["time"])
    row = [x or 0. for x in curve[max(0, lo):hi + 2]]
    return " ".join(f"{x:.1f}" for x in [0.] * max(0, -lo) + row + [0.] * (hi + 2 - max(0, lo) - len(row)))


if curve:
    import score_style
    voice = dict(voice, f0=" ".join(f"{x:.1f}" for x in score_style.hertz(score_style.ears()(librosa.load(folder / "prompt.wav", sr=24000)[0]))))
prompt = data.process(voice, str(folder / "prompt.wav"))
work = [(a.seed, m, seg[m["index"]]) for m in part if not seg[m["index"]].exists()]
work += [(seed, m, Path(to) / f"part{a.part}" / seg[m["index"]].name) for to, seed in a.also for m in part if m["index"] in (a.only or [])]
for n, (seed, m, file) in enumerate(work, 1):
    print(f"重唱 {n}/{len(work)}", flush=True)
    for again in range(4):  # half precision now and then gives sound that is not a number
        torch.manual_seed(seed + again * 31)
        f0 = bent(m)
        if curve and not again:
            print("照原唱的起伏" if f0 else "没有原唱的起伏，照谱唱", flush=True)
        with torch.no_grad():
            x = model.infer(dict(prompt=prompt, target=data.process(dict(m, f0=f0) if f0 else dict(m), None)), auto_shift=False, pitch_shift=0,
                            n_steps=cfg.infer.n_steps, cfg=cfg.infer.cfg if a.guidance is None else a.guidance, control="melody" if f0 else "score", use_fp16=True).squeeze().cpu().numpy()
        if np.isfinite(x).all():
            break
    else:
        raise SystemExit("演唱模型算出了无效的声音，请重试。")
    tmp = file.with_suffix(".tmp")
    sf.write(tmp, x, 24000, format="WAV", subtype="FLOAT")
    tmp.replace(file)
print(f"完成 {time.time() - t:.1f} 秒，显存峰值 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
