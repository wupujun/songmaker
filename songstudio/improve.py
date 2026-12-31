"""Sing, score, repair the weak lines, score again. Everything runs on this computer, no language model is asked.

    python -m songstudio.improve <song> <folder of a take> [--mark 54.5 129] [--yes] [--rounds 1]

Without --yes it only scores the take and lists the weak lines, so that a person can decide. With it, every round sings the
passages of the weakest lines (and of the marked ones) in several ways, keeps the best way for each passage and puts the song
together again. A passage is sung on its own seed, so exchanging it and finishing the whole song once more is the same as
singing the whole song with that recipe: one voice sample, one tone and one loudness for all. The best version is always kept.

The take is a folder made by songstudio.resinger in the voice of the original. Results: improve.json, and best.wav if a round helped.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from songstudio import resing

SCORE = resing.TOOLS.parent / "eval/run.sh"
WAYS = [(None, (11, 12, 13)), (1., (14,))]  # (guidance, seeds); None is the guidance of the take
WEAKEST, ROUNDS = 3, 3
GOAL, FLOOR = .85, .78  # mean of the lines and the worst line; a first guess; a song accepted by ear has .825 and .71
GAIN, LOSS = .01, .05   # a passage must win this much, and no line of the song may lose more
UNHEARD = 1 / 3  # up to this share of a line may be missed by the ear model: weak syllables are sung weakly on purpose
FAKE = .03  # nor may the voice sound less like a person than before by more than this


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def line_scores(row, times, sizes):
    """Score of every sung line: how close it is to the original, less when much of it was not heard.

    The interludes are left out: what separation leaves there says nothing about the singing."""
    points, missed = row["points"]["total"], [0] * len(times)
    for d in (row.get("words") or {}).get("doubt", []):
        missed[d["line"]] += 1
    out = []
    for (a, b), size, miss in zip(times, sizes, missed):
        part = [x for x in points[int(a * 10):int(b * 10) + 1] if x is not None]
        out.append(round((sum(part) / len(part) if part else 0) * (1 - max(0, miss / max(1, size) - UNHEARD)), 3))
    return out


def score(song, take, sounds, out):
    """[{total, real, lines}] for the vocals in `sounds`."""
    subprocess.run(["bash", str(SCORE), "score.py", str(song), "--vocals", *map(str, sounds), "--words", str(take), "--out", str(out)],
                   check=True, capture_output=True, text=True)
    rows, facts = load(out), load(take)
    sizes = [len("".join(x.split())) for x in facts["lines"]]
    result = []
    for s in sounds:
        lines = line_scores(rows[str(s)], facts["times"], sizes)
        result.append(dict(total=rows[str(s)]["total"], real=rows[str(s)]["real"], heard=rows[str(s)]["words"]["right"],
                           mean=round(sum(lines) / len(lines), 3), lines=lines))
    return result


def passed(s, marked=()):
    return s["mean"] >= GOAL and min(s["lines"]) >= FLOOR and not marked


def weak(lines, marked=()):
    """Numbers of the lines to repair: the marked ones and the weakest."""
    order = sorted(range(len(lines)), key=lambda n: lines[n])
    return sorted(set(marked) | set(order[:WEAKEST]))


def passages(parts, times, lines):
    """{index of a passage: its lines} for the passages that hold one of `lines`."""
    inside = {m["index"]: [n for n, (a, b) in enumerate(times) if a < m["core"][1] - .05 and b > m["core"][0] + .05] for m in parts}
    return {i: v for i, v in inside.items() if set(v) & set(lines)}


def choose(parts, now, tries, wanted):
    """{passage: number of the try} where a try is better: the lines asked for count twice, and none may get much worse."""
    best, natural = {}, [s["real"] >= now["real"] - FAKE for s in tries]
    for i, v in parts.items():
        worth = lambda s: sum(s["lines"][n] * (1 + (n in wanted)) for n in v) / sum(1 + (n in wanted) for n in v)
        fit = [(worth(s), k) for k, s in enumerate(tries) if natural[k] and all(s["lines"][n] > now["lines"][n] - LOSS for n in v)]
        if fit and max(fit)[0] > worth(now) + GAIN:
            best[i] = max(fit)[1]
    return best


def put_together(folder, sung, name, log):
    """One finished voice of the whole song from a folder of passages."""
    features = load(load(folder / "take.json")["features"])
    shutil.rmtree(folder / f"{name}-joined", ignore_errors=True)
    resing.call("check_song", folder / "target.json", features["vocals"], features["backing"], sung, folder / f"{name}-joined", resing.ALIGNER, log=log)
    resing.call("finish", folder / "original.json", folder / "target.json", features["vocals"], folder / f"{name}-joined/clean.wav", folder / f"{name}.wav", log=log)
    return folder / f"{name}.wav"


def one_round(song, folder, now, marked, number, tell):
    """(scores, vocal, passages sung another way) of the song with the best way for every weak passage, or None."""
    take, log, sung = load(folder / "take.json"), folder / "log.txt", folder / "sung"
    wanted = weak(now["lines"], marked)
    parts = passages(load(sung / "part1/score.json"), take["times"], wanted)
    tell(f"第 {number} 轮：重唱 {'、'.join(take['lines'][n] for n in wanted)}")
    folders, ways = [], []
    for guidance, seeds in WAYS:
        guidance = guidance or take["settings"]["guidance"]
        seeds = [take["settings"]["seed"] + number * 1000 + s for s in seeds]
        made = [folder / f"round{number}-{len(folders) + k}" for k in range(len(seeds))]
        for f in made:
            shutil.rmtree(f, ignore_errors=True)
            shutil.copytree(sung, f)
        more = [[str(f), s] for f, s in zip(made[1:], seeds[1:])]
        resing.call("render_score", folder / "target.json", load(take["features"])["vocals"], made[0], "--part", 1, "--parts", 1, "--seed", seeds[0],
                    "--prompt", sung / "part1", "--curve", folder / "curve.json", "--guidance", guidance, "--only", json.dumps(list(parts)),
                    *(["--also", json.dumps(more)] if more else []), log=log, gpu=take["settings"]["card"])
        folders += made
        ways += [dict(seed=s, guidance=guidance) for s in seeds]
    tell(f"第 {number} 轮：试了 {len(folders)} 种唱法，正在打分")
    with ThreadPoolExecutor(2) as pool:
        sounds = list(pool.map(lambda f: put_together(folder, f, f.name + "-voice", log), folders))
    tries = score(song, folder / "take.json", sounds, folder / f"round{number}.json")
    best = choose(parts, now, tries, wanted)
    if not best:
        return None
    new = folder / f"round{number}-best"
    shutil.rmtree(new, ignore_errors=True)
    shutil.copytree(sung, new)
    for i, k in best.items():
        shutil.copy(folders[k] / f"part1/seg{int(i):03}.wav", new / "part1")
    tell(f"第 {number} 轮：带着选好的唱法合成整首，再打分")
    sound = put_together(folder, new, f"round{number}-voice", log)
    after = score(song, folder / "take.json", [sound], folder / f"round{number}-best.json")[0]
    return after, sound, new, {i: ways[k] | dict(lines=[take["lines"][n] for n in parts[i]]) for i, k in best.items()}


def improve(song, folder, marks=(), go=False, rounds=ROUNDS, tell=print):
    """Scores of the take and of every round. marks: seconds of the song where a person heard something wrong."""
    song, folder, began = Path(song).resolve(), Path(folder).resolve(), time.time()
    take = load(folder / "take.json")
    marked = [n for n, (a, b) in enumerate(take["times"]) if any(a - .3 <= t <= b + .3 for t in marks)]
    tell("正在给整首打分")
    now = score(song, folder / "take.json", [folder / "vocal.wav"], folder / "first.json")[0]
    show = lambda s: [dict(line=take["lines"][n], at=take["times"][n][0], score=s["lines"][n]) for n in weak(s["lines"], marked)]
    out = dict(goal=dict(mean=GOAL, line=FLOOR), first=now, weak=show(now), rounds=[], seconds=round(time.time() - began), passed=passed(now, marked))
    tell(f"整首 {now['total']}，按句平均 {now['mean']}，最弱的：" + "、".join(f"{x['line']} {x['score']}" for x in out["weak"]))
    for number in range(1, rounds + 1) if go and not out["passed"] else ():
        since = time.time()
        got = one_round(song, folder, now, marked, number, tell)
        kept = bool(got) and got[0]["mean"] > now["mean"] and got[0]["real"] >= now["real"] - FAKE and all(b > a - LOSS for a, b in zip(now["lines"], got[0]["lines"]))
        out["rounds"].append(dict(kept=kept, seconds=round(time.time() - since), score=got and got[0], ways=got and got[3]))
        tell(f"第 {number} 轮：" + (f"整首 {got[0]['total']}，按句平均 {got[0]['mean']}，" if got else "没有更好的唱法，") + ("采用" if kept else "保留原来的"))
        if not kept:
            break
        now, _, new, _ = got
        shutil.copy(got[1], folder / "best.wav")
        shutil.rmtree(folder / "sung")
        shutil.copytree(new, folder / "sung")
        marked = []  # sung again; whether it is right now is for the person to hear
        out["passed"] = passed(now)
        if out["passed"]:
            break
    out.update(best=now, total_seconds=round(time.time() - began))
    (folder / "improve.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--mark", type=float, nargs="*", default=[], help="seconds where something is wrong")
    ap.add_argument("--yes", action="store_true", help="repair without asking")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    a = ap.parse_args()
    out = improve(a.song, a.folder, a.mark, a.yes, a.rounds)
    if not a.yes and not out["passed"]:
        if not sys.stdin.isatty():
            print("没有达到目标。要自动优化，请加 --yes 再运行。")
        elif input("没有达到目标，要自动优化吗？(y/n) ").strip().lower() in ("y", "是", "要"):
            improve(a.song, a.folder, a.mark, True, a.rounds)


if __name__ == "__main__":
    main()
