"""读取 config.toml，提供全局配置和派生路径（不依赖 torch，可在测试中直接导入）。"""
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _expand(p: str) -> Path:
    p = Path(os.path.expanduser(p))
    return p if p.is_absolute() else ROOT / p


def load(path: Path | None = None) -> dict:
    with open(path or os.getenv("SONGSTUDIO_CONFIG", ROOT / "config.toml"), "rb") as f:
        return tomllib.load(f)


CFG = load()
ACE_DIR = _expand(CFG["paths"]["ace_step_dir"])
SEEDVC_DIR = _expand(CFG["paths"]["seedvc_dir"])
LIBRARY_DIR = _expand(os.getenv("SONGSTUDIO_LIBRARY", CFG["paths"]["library_dir"]))
LIBRARY_DIR_WIN = CFG["paths"].get("library_dir_windows", "")
DATA_DIR = _expand(os.getenv("SONGSTUDIO_DATA", CFG["paths"]["data_dir"]))
OUT_DIR = DATA_DIR / "outputs"        # 生成的临时文件、预览
STEMS_DIR = DATA_DIR / "stems"        # 分轨缓存：stems/<歌名>/{vocals,drums,bass,other}.mp3
VOICE_DIR = DATA_DIR / "voice"
VOICE_FILE = VOICE_DIR / "my_voice.wav"
PROMPTS_DIR = ROOT / "prompts"
SCRIPTS_DIR = ROOT / "scripts"
for d in (OUT_DIR, STEMS_DIR, VOICE_DIR, LIBRARY_DIR):
    d.mkdir(parents=True, exist_ok=True)
