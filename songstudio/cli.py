"""给命令行和 AI 助手用的入口。

    python -m songstudio.cli providers [--mock]              各个模型用的是哪个，还缺什么
    python -m songstudio.cli voices | songs [--mock]         可用的声音、已有的作品
    python -m songstudio.cli schema                          create 认识哪些字段
    python -m songstudio.cli create 请求.json|- [--mock]      做一首歌

标准输出只有一个 JSON 对象：{"ok": true, ...} 或 {"ok": false, "error": {"code", "message"}}；进度写到标准错误，每行一个 JSON。
退出码：0 成功，1 没做成，2 请求写错了，3 显卡正被工作室使用。
"""
import argparse
import contextlib
import json
import socket
import sys

FAILED, BAD, BUSY = 1, 2, 3
# create 对外开放的字段：名字 → (类型, 说明)。其余字段只给界面用。
FIELDS = {
    "lyrics": (str, "必填。歌词，用 [Verse]、[Chorus] 等分段，每句一行"),
    "caption": (str, "风格、乐器、情绪，英文效果较好，例如 warm folk, acoustic guitar"),
    "title": (str, "歌名"),
    "bpm": (int, "速度，40 到 220；不填由模型决定"),
    "seconds": (int, "时长，10 到 480 秒，默认 180"),
    "language": (str, "zh、en 等，默认 zh"),
    "seed": (int, "随机种子；填一样的也不保证做出同一首，编曲那一步仍是随机的"),
    "use_voice": (bool, "true 就用 voice_id 那个声音唱"),
    "voice_id": (str, "voices 命令列出的 id；不填用当前声音"),
    "shift": (int, "换声时升降几个半音，-12 到 12"),
    "polish": (bool, "轻度美化"),
}
LIMITS = {"bpm": (40, 220), "seconds": (10, 480), "shift": (-12, 12)}


class Refused(Exception):
    def __init__(self, code, message, status):
        super().__init__(message)
        self.code, self.status = code, status


def parse(text):
    """检查请求；一次说清所有问题，好让 AI 一次改对。"""
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise Refused("bad_json", f"不是有效的 JSON：{exc}", BAD) from None
    if not isinstance(data, dict):
        raise Refused("bad_request", "请求要是一个 JSON 对象。", BAD)
    wrong = [f"不认识的字段 {k}" for k in data if k not in FIELDS]
    for k, v in data.items():
        if k in FIELDS and type(v) is not FIELDS[k][0]:
            wrong.append(f"{k} 要是 {FIELDS[k][0].__name__}")
        elif k in LIMITS and not LIMITS[k][0] <= v <= LIMITS[k][1]:
            wrong.append(f"{k} 要在 {LIMITS[k][0]} 到 {LIMITS[k][1]} 之间")
    if not str(data.get("lyrics") or "").strip():
        wrong.append("缺少 lyrics")
    if wrong:
        raise Refused("bad_request", "；".join(wrong), BAD)
    return data


def schema():
    kinds = {str: "string", int: "integer", bool: "boolean"}
    props = {k: dict(type=kinds[t], description=d, **(dict(minimum=LIMITS[k][0], maximum=LIMITS[k][1]) if k in LIMITS else {}))
             for k, (t, d) in FIELDS.items()}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": props,
            "required": ["lyrics"], "additionalProperties": False}


def studio_running():
    from .config import CFG
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", CFG["server"]["port"])) == 0


def create(data):
    from . import jobs, providers
    from .workflows import full_song
    from .workflows.studio import Studio
    if not providers.mocked() and studio_running():
        raise Refused("studio_running", "工作室开着，正占用显卡。请先在网页里做，或关掉工作室再用命令行。", BUSY)
    engine = providers.create("music")
    engine.load()
    done = None
    with jobs.start("命令行生成"):
        for x in full_song.run(full_song.SongRequest(**data), Studio(engine)):
            if isinstance(x, full_song.SongResult):
                done = x
            else:
                print(json.dumps({"progress": x.text.strip()}, ensure_ascii=False), file=sys.stderr, flush=True)
    return dict(title=done.title, seed=done.seed, bpm=done.bpm, files=list(done.saved), message=done.message, mock=providers.mocked())


def list_providers():
    from . import providers
    out = {}
    for kind in providers.KINDS:
        name = providers.chosen(kind)
        try:
            missing = providers.create(kind).missing()
        except (ImportError, OSError, providers.ProviderError) as exc:
            missing = [str(exc)]
        out[kind] = dict(name=name, ready=not missing, missing=missing)
    return dict(providers=out)


def list_voices():
    from . import voice
    data = voice.catalog()
    return dict(voices=[dict(id=k, name=v) for k, v in data["items"].items()], current=data["current"])


def list_songs():
    from . import library, records
    return dict(songs=[dict(file=str(p), title=library.parse(p.stem)["title"], kind=library.parse(p.stem)["kind"] or "AI 原唱",
                            seed=records.read(p).get("seed")) for p in library.files()])


def main(argv=None):
    ask = argparse.ArgumentParser(prog="python -m songstudio.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("command", choices=["providers", "voices", "songs", "schema", "create"])
    ask.add_argument("request", nargs="?", help="create 的请求文件，- 表示从标准输入读")
    ask.add_argument("--mock", action="store_true", help="不用显卡，换成模拟的模型，作品放在 data/mock")
    args = ask.parse_args(argv)
    out = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):  # 模型自己打印的字不能混进 JSON
            data = None
            if args.command == "create":
                if not args.request:
                    raise Refused("bad_request", "请给出请求文件，或用 - 从标准输入读。", BAD)
                try:
                    data = parse(sys.stdin.read() if args.request == "-" else open(args.request, encoding="utf-8").read())
                except OSError as exc:
                    raise Refused("bad_request", f"读不到请求文件：{exc}", BAD) from None
            if args.mock:
                from .mockmode import turn_on
                turn_on()
            answer = {"providers": list_providers, "voices": list_voices, "songs": list_songs,
                      "schema": lambda: dict(schema=schema()), "create": lambda: create(data)}[args.command]()
        status = 0
        answer = dict(ok=True, **answer)
    except Refused as exc:
        status, answer = exc.status, dict(ok=False, error=dict(code=exc.code, message=str(exc)))
    except KeyboardInterrupt:
        status, answer = FAILED, dict(ok=False, error=dict(code="cancelled", message="已取消，没有保存。"))
    except Exception as exc:  # noqa: BLE001 - 无论怎样都要给出 JSON
        status, answer = FAILED, dict(ok=False, error=dict(code="failed", message=str(getattr(exc, "message", exc)) or type(exc).__name__))
    print(json.dumps(answer, ensure_ascii=False), file=out, flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
