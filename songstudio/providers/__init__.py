"""按 config.toml 的 [providers] 选用哪个实现；SONGMAKER_MOCK=1 时全部换成模拟的。"""
import importlib
import os
from functools import lru_cache

from ..config import CFG
from .base import MusicEngine, ProviderError, ScoreSinger, StemSeparator, VoiceConverter

KINDS = {"music": MusicEngine, "voice": VoiceConverter, "stems": StemSeparator, "singer": ScoreSinger}
BUILT_IN = {
    "music": {"ace_step": "songstudio.engine:Engine", "mock": "songstudio.providers.mock:MockMusic"},
    "voice": {"seed_vc": "songstudio.providers.seed_vc:SeedVC", "mock": "songstudio.providers.mock:MockVoice"},
    "stems": {"demucs": "songstudio.providers.demucs:Demucs", "mock": "songstudio.providers.mock:MockStems"},
    "singer": {"soulx": "songstudio.providers.soulx:SoulX", "mock": "songstudio.providers.mock:MockSinger"},
}
DEFAULT = {"music": "ace_step", "voice": "seed_vc", "stems": "demucs", "singer": "soulx"}


def mocked():
    return os.environ.get("SONGMAKER_MOCK") == "1"


def chosen(kind):
    """配置里写的名字，或自己的实现「包.模块:类」。"""
    return "mock" if mocked() else CFG.get("providers", {}).get(kind, DEFAULT[kind])


def create(kind, name=None):
    """新建一个实现。名字写错或缺方法时，说明是哪一项。"""
    name = name or chosen(kind)
    target = BUILT_IN[kind].get(name, name)
    if ":" not in target:
        raise ProviderError(f"config.toml 的 [providers] {kind} = \"{name}\" 不认识，可以用：{'、'.join(BUILT_IN[kind])}，或「包.模块:类」。")
    module, _, cls = target.partition(":")
    made = getattr(importlib.import_module(module), cls)()
    if not isinstance(made, KINDS[kind]):
        lacks = [m for m in dir(KINDS[kind]) if not m.startswith("_") and not hasattr(made, m)]
        raise ProviderError(f"{target} 缺少接口要求的：{'、'.join([*lacks, *([] if hasattr(made, 'name') else ['name'])])}")
    return made


@lru_cache(maxsize=None)
def _shared(kind, name):
    return create(kind, name)


def get(kind):
    """共用的实现。作曲引擎要占显卡，由启动程序用 create("music") 建一个再传进来。"""
    return _shared(kind, chosen(kind))
