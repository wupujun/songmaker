"""llama-server（Windows 上）的检测和调用（经 PowerShell 转发，见 scripts/ollama_call.ps1）。不依赖 torch。

llama-server 提供 OpenAI 兼容 API：GET /v1/models、POST /v1/chat/completions。
WSL 是 NAT 网络，连不到 Windows 的 127.0.0.1，所以所有 HTTP 调用经 PowerShell 转发。
"""
import json
import os
import subprocess
import time
import uuid

from .config import CFG, SCRIPTS_DIR
from .providers import mocked

OCFG = CFG.get("llm", {})
LLAMA_PORT = int(OCFG.get("port", 18085))
WIN_TMP = "/mnt/c/Windows/Temp"
_cache = {"t": 0.0, "status": None}


def _winpath(p) -> str:
    return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()


def _tmp_dir() -> str:
    """Windows 用户的 %TEMP%（WSL 路径），PowerShell 和 WSL 都能读写。"""
    win = subprocess.run(["cmd.exe", "/c", "echo %TEMP%"], capture_output=True, text=True,
                         cwd="/mnt/c").stdout.strip()
    p = subprocess.run(["wslpath", "-u", win], capture_output=True, text=True).stdout.strip() if win else ""
    return p if p and os.path.isdir(p) else WIN_TMP


TMP = None


def _ps(script: str, *args, timeout: int = 60):
    return subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                           _winpath(SCRIPTS_DIR / script), *args], capture_output=True, text=True, timeout=timeout)


def call(path: str, body: dict | None = None, timeout: int | None = None) -> dict:
    """调用 llama-server HTTP API；失败抛 RuntimeError。"""
    global TMP
    TMP = TMP or _tmp_dir()
    timeout = timeout or OCFG.get("timeout_seconds", 600)
    tag = uuid.uuid4().hex[:8]
    fin, fout = os.path.join(TMP, f"ss_{tag}_in.json"), os.path.join(TMP, f"ss_{tag}_out.json")
    try:
        args = ["-Path", path, "-Out", _winpath(fout), "-Timeout", str(timeout), "-Port", str(LLAMA_PORT)]
        if body is not None:
            with open(fin, "w", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False)
            args += ["-In", _winpath(fin)]
        r = _ps("ollama_call.ps1", *args, timeout=timeout + 30)
        if r.returncode or not os.path.exists(fout):
            raise RuntimeError((r.stderr or r.stdout or "无响应").strip().splitlines()[0][:200])
        with open(fout, encoding="utf-8") as f:
            return json.load(f)
    finally:
        for p in (fin, fout):
            try:
                os.remove(p)
            except OSError:
                pass


def list_models() -> list[str]:
    data = call("/v1/models", timeout=10)
    models = data.get("data") or data.get("models") or []
    out = []
    for m in models:
        if isinstance(m, dict):
            out.append(m.get("id") or m.get("name") or "")
        else:
            out.append(str(m))
    return [m for m in out if m]


def pick_model(models: list[str]) -> str | None:
    """按 config 的 preferred_models 顺序挑选；没有就挑名字带 qwen 的；再没有就第一个。"""
    for want in OCFG.get("preferred_models", []):
        for m in models:
            if m == want or (":" not in want and m.split(":")[0] == want):
                return m
    return next((m for m in models if "qwen" in m.lower()), models[0] if models else None)


def status(auto_start: bool | None = None, max_age: float = 20.0) -> dict:
    """返回 {up, model, models, message}；结果缓存 max_age 秒。llama-server 由用户自行启动，不自动拉起。"""
    if mocked():
        return {"up": False, "model": None, "models": [], "message": "模拟模式"}
    if not OCFG.get("enabled", True):
        return {"up": False, "model": None, "models": [], "message": "已在 config.toml 关闭 LLM（llama-server）"}
    now = time.time()
    if _cache["status"] and now - _cache["t"] < max_age and _cache["status"]["up"]:
        return _cache["status"]
    try:
        models = list_models()
    except Exception as e:  # noqa: BLE001
        print(f"[ollama] {type(e).__name__}: {str(e)[:200]}", flush=True)
        st = {"up": False, "model": None, "models": [],
              "message": f"本地写词模型没有开（llama-server，端口 {LLAMA_PORT}）。用 DeepSeek 写词不受影响。"}
        _cache.update(t=now, status=st)
        return st
    model = pick_model(models)
    msg = f"llama-server 运行中，写词模型：{model}" if model else "llama-server 运行中，但没有可用模型"
    st = {"up": True, "model": model, "models": models, "message": msg}
    _cache.update(t=time.time(), status=st)
    return st


def chat(system: str, user: str, model: str, fmt: str = "json", temperature: float = 0.7) -> str:
    """OpenAI 兼容的 chat completions。fmt 参数保留以兼容旧调用，llama-server 不支持强制 JSON。"""
    req = {"model": model, "stream": False, "temperature": temperature,
           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    data = call("/v1/chat/completions", req)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"llama-server 返回空 choices：{str(data)[:200]}")
    return choices[0].get("message", {}).get("content", "")


if __name__ == "__main__":
    print(json.dumps(status(), ensure_ascii=False, indent=1))
