"""ACE-Step 测速：python scripts/bench_ace.py <后端,逗号分隔> <测试项: lm,lm_nocfg,dit> [秒数]
例：scripts/bench.sh（会先按 gpu.plan 安排显卡）。需要先停掉 Studio 腾出显存。"""
import os, sys, time, json, tomllib
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import tomllib
ACE = os.path.expanduser(tomllib.load(open(os.path.join(HERE, "config.toml"), "rb"))["paths"]["ace_step_dir"])
sys.path.insert(0, ACE)
os.chdir(ACE)
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="WARNING")
from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music
ROOT = os.getcwd()
backends = sys.argv[1].split(",")          # e.g. pt,vllm
tests = sys.argv[2].split(",")             # lm,lm_nocfg,dit
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 60
t = tomllib.load(open(os.path.join(HERE, "prompts/zh_folk.toml"), "rb"))
res = {}
t0 = time.time(); dit = AceStepHandler(); dit.initialize_service(project_root=ROOT, config_path="acestep-v15-turbo", device="cuda")
res["load_dit"] = round(time.time() - t0, 1)
def run(name, llm, **kw):
    p = GenerationParams(caption=t["caption"], lyrics=t["lyrics"].strip(), bpm=t["bpm"], duration=dur, vocal_language="zh", seed=42, **kw)
    s = time.time(); r = generate_music(dit, llm, p, GenerationConfig(batch_size=1, audio_format="mp3", use_random_seed=False, seeds=[42]), save_dir="/tmp/bench_out")
    res[name] = round(time.time() - s, 1) if r.success else f"FAIL {r.error}"
    print(name, res[name], flush=True)
for be in backends:
    llm = LLMHandler()
    s = time.time(); st, ok = llm.initialize(checkpoint_dir=ROOT + "/checkpoints", lm_model_path="acestep-5Hz-lm-1.7B", backend=be, device="cuda:1")
    res[f"load_lm_{be}"] = round(time.time() - s, 1) if ok else f"FAIL {st[:200]}"
    print("load", be, res[f"load_lm_{be}"], flush=True)
    if not ok: continue
    if "lm" in tests: run(f"{be}_lm", llm)
    if "lm" in tests: run(f"{be}_lm_2nd", llm)
    if "lm_nocfg" in tests: run(f"{be}_lm_nocfg", llm, lm_cfg_scale=1.0)
    llm.unload() if hasattr(llm, "unload") else None
    del llm
    import torch, gc; gc.collect(); torch.cuda.empty_cache()
if "dit" in tests:
    run("dit_only", None, thinking=False)
print(json.dumps(res, ensure_ascii=False))
