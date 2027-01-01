"""模拟模式的开关。必须在读入 config 之前调用，所以这个文件不引用别的模块。"""
import os
from pathlib import Path


def turn_on():
    """全部模型换成模拟的，数据另放一处，不碰真的作品和声音。"""
    home = Path(os.environ.get("SONGSTUDIO_MOCK_HOME") or Path(__file__).resolve().parent.parent / "data/mock").resolve()
    os.environ.update(SONGMAKER_MOCK="1", SONGSTUDIO_DATA=str(home), SONGSTUDIO_LIBRARY=str(home / "library"))
    from .providers.mock import demo_voice
    demo_voice()
