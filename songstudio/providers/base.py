"""第三方模型的接口。主程序只认这里写的方法，换模型时只写一个新的实现，不改别处。

每个实现都要通过 tests/test_contract.py，验收标准见 docs/acceptance.md。
约定：
- 出错时抛 ProviderError，说明写给用户看；不要返回半成品。
- 输出先写到别处，做好了再放到 `out`，失败时 `out` 不存在。
- 除 MusicEngine 的 generate / preview / polish / write_lyrics_builtin 自己加显卡锁外，其他方法由调用方加锁（gpu.GPU_LOCK）。
- 这个文件不依赖任何模型、torch 或 Gradio。
"""
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable, Protocol, TypedDict, runtime_checkable

STEMS = ("vocals", "drums", "bass", "other")


class ProviderError(RuntimeError):
    """模型没有完成。文字直接显示给用户。"""


class Take(TypedDict, total=False):
    """一次作曲的结果。path 旁边有同名的 .json（schema、id、seed、lyrics 等）；认得出歌词时间时还有 .lrc。"""
    path: str
    seed: int
    reference_lrc: str


class Sung(TypedDict):
    """照谱唱的结果。lost 是没唱清、已略过的歌词行。"""
    mix: Path
    made: Take
    note: str
    lost: list[str]


@runtime_checkable
class Provider(Protocol):
    name: str

    def missing(self) -> list[str]:
        """还缺哪些文件或程序；空列表表示可以用。只看文件，不载入模型。"""


@runtime_checkable
class MusicEngine(Provider, Protocol):
    """作曲并演唱。现用 ACE-Step。"""

    def load(self) -> None: ...

    def generate(self, caption: str, lyrics: str, bpm: int | None, duration: float, lang: str,
                 seed: int | None = None, reference_opts: dict | None = None) -> Take:
        """整首歌。同一个 seed 要原样写回结果。"""

    def preview(self, caption: str, lyrics: str, bpm: int | None, lang: str,
                seed: int | None = None, reference_opts: dict | None = None) -> Take:
        """约 30 秒的副歌。"""

    def polish(self, audio, caption: str, lyrics: str, bpm: int | None, lang: str, reference) -> Take:
        """轻度美化一首唱好的歌，长度不变。"""

    def encode(self, wav) -> str:
        """歌曲的节奏编码；认不出时返回空字符串。"""

    def describe(self, codes: str) -> dict[str, Any]:
        """从节奏编码认出 caption、bpm、duration、keyscale、language、timesignature、lyrics；success 说明成没成。"""

    def write_lyrics_builtin(self, query: str, lang: str) -> dict[str, Any]:
        """没有写词模型时的后备：{lyrics, caption, bpm}。"""

    def trim(self) -> None:
        """把用不到的显存还给系统。"""

    def lm_parked(self) -> AbstractContextManager:
        """临时腾出显存给别的模型。"""


@runtime_checkable
class VoiceConverter(Provider, Protocol):
    """把整首歌的人声换成参考录音的音色。现用 Seed-VC。"""

    def convert(self, song, reference, out, shift: int = 0) -> None:
        """写出 out（mp3，长度和 song 相同）。shift 是半音数，伴奏一起变调。"""


@runtime_checkable
class StemSeparator(Provider, Protocol):
    """拆成人声、鼓、贝斯、其他。现用 Demucs。"""

    def separate(self, source, folder) -> None:
        """在 folder 里写出 STEMS 里每一轨的 mp3，长度都和 source 相同。"""


@runtime_checkable
class ScoreSinger(Provider, Protocol):
    """先作曲，再用所选声音照着谱子重唱。现用 SoulX-Singer 等一组工具。"""

    def usable(self, lyrics: str) -> bool:
        """这份歌词能不能照谱唱。"""

    def sing(self, make: Callable[[int], Take], lyrics: str, key: str, sample, middle: float,
             gpu: Callable[[], AbstractContextManager], takes: int, cleaned: bool, tell: Callable[[str], None]) -> Sung:
        """make(n) 作第 n 次曲，最多 takes 次。key、sample、middle 是声音的编号、录音和常用音高。唱不成抛 ValueError。"""
