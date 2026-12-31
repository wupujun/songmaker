"""风格模板（prompts/*.toml）和「一句话写歌」示例提示词。不依赖 torch。"""
import re
import tomllib

from .config import PROMPTS_DIR

# (界面显示名, 文件名)
TEMPLATES = [
    ("🎹 中文 · 流行抒情", "default_zh_song.toml"),
    ("🎸 中文 · 民谣", "zh_folk.toml"),
    ("🏮 中文 · 国风", "zh_guofeng.toml"),
    ("🌃 中文 · 城市 R&B", "zh_city_rnb.toml"),
    ("🤘 中文 · 摇滚", "zh_rock.toml"),
    ("🎤 中文 · 说唱", "zh_rap.toml"),
    ("🎹 English · Pop Ballad", "en_pop_ballad.toml"),
    ("🤠 English · Country-Pop 叙事", "en_country_pop.toml"),
    ("✨ English · 80s Synth-Pop", "en_synthpop.toml"),
    ("🪩 English · Dance-Punk 电子", "en_dance_punk.toml"),
]
NAMES = [n for n, _ in TEMPLATES]
FILE = dict(TEMPLATES)
T = {name: tomllib.load(open(PROMPTS_DIR / f, "rb")) for name, f in TEMPLATES}

# 点模板时填进「一句话写歌」输入框的示例提示词：(中文, English)
PROMPTS = {
    "default_zh_song.toml": ("一首温暖治愈的华语流行抒情歌，关于夜里独自回家时想起的人，钢琴和木吉他开场，副歌加入弦乐和鼓逐渐推高，清澈温柔的女声",
                             "A warm, healing pop ballad about thinking of someone on the walk home at night, piano and acoustic guitar intro, strings and drums building in the chorus, clear gentle female vocal"),
    "zh_folk.toml": ("一首关于回到小城老车站的民谣，木吉他指弹，口琴点缀，像讲故事一样的温暖略带沙哑的男声",
                     "A folk song about returning to the old train station in my small hometown, fingerpicked acoustic guitar, harmonica accents, warm slightly husky male vocal telling a story"),
    "zh_guofeng.toml": ("一首江南烟雨里思念故乡的国风歌曲，古筝和竹笛主奏，琵琶点缀，五声音阶旋律，空灵婉转的女声",
                        "A Chinese traditional-style song about missing home in the misty rain of Jiangnan, guzheng and bamboo flute lead, pipa accents, pentatonic melody, ethereal graceful female vocal"),
    "zh_city_rnb.toml": ("一首深夜开车穿过城市的慵懒 R&B，电钢琴和弦，律动贝斯，轻快鼓机，丝滑带转音的男声",
                         "A laid-back late-night city R&B song about driving through the city after midnight, Rhodes electric piano, groovy bass, light drum machine, smooth male vocal with runs"),
    "zh_rock.toml": ("一首关于地下室乐队不放弃梦想的热血摇滚，失真电吉他，有力的鼓和贝斯，大合唱式副歌，高亢有爆发力的男声",
                     "An anthemic rock song about a basement band that refuses to give up, distorted guitars, driving drums and bass, gang-vocal chorus, powerful soaring male vocal"),
    "zh_rap.toml": ("一首关于在出租屋里拼搏的励志说唱，Boom Bap 鼓点，钢琴采样，厚重的 808，男声说唱主歌，女声旋律副歌",
                    "A motivational hip-hop song about grinding from a tiny rented room, boom bap drums, piano sample loop, deep 808, confident male rap verses, melodic female hook"),
    "en_pop_ballad.toml": ("一首抒情流行歌，关于为离开的人留一扇窗，钢琴开场，弦乐慢慢推高到最后的副歌，真挚的女声",
                           "An emotional English pop ballad about leaving the window open for someone who left, piano-led intro, strings building into a big final chorus, heartfelt female vocal"),
    "en_country_pop.toml": ("一首乡村流行歌，讲十七岁的夏天开着车窗唱歌，明亮的木吉他扫弦和班卓琴，好跟唱的副歌，青春明亮的女声像在讲故事",
                            "An upbeat country-pop storytelling song about a teenage summer singing with the windows down, bright strummed acoustic guitar and banjo, singalong chorus, youthful bright female vocal"),
    "en_synthpop.toml": ("一首 80 年代风格的合成器流行歌，关于霓虹城市里心动的一夜，脉冲合成器贝斯，门限混响鼓，闪烁的琶音，自信明亮的女声",
                         "An 80s-inspired synth-pop song about one electric night in a neon city, pulsing analog synth bass, gated reverb drums, sparkling arpeggios, confident bright female vocal"),
    "en_dance_punk.toml": ("一首 dance-punk 电子歌，关于在派对上发现自己变老了，鼓机四拍和牛铃，循环的合成器贝斯，乐器一层层叠加越来越满，男声半念半唱、最后变成呐喊",
                           "A dance-punk indie electronic song about realizing you're the oldest one at the party, four-on-the-floor drum machine and cowbell, looping synth bass, layers building one by one, deadpan half-spoken male vocal turning into a shouted chant"),
}
ALL_PROMPTS = {p for pair in PROMPTS.values() for p in pair}
LANG_CHOICES = ["自动", "中文", "English"]


def template_fields(name):
    """(caption, lyrics, bpm, duration, vocal_language)"""
    t = T[name]
    return t["caption"], t["lyrics"].strip(), t["bpm"], t.get("duration", 180), t.get("vocal_language", "zh")


def template_label(name) -> str:
    """模板生成的作品用的歌名，如「民谣」「80sSynth-Pop」。"""
    return name.split(" · ", 1)[1].replace(" ", "")


def lang_of(choice, fallback="zh"):
    return {"中文": "zh", "English": "en"}.get(choice) or fallback


def tpl_prompt(name, lang_choice):
    zh, en = PROMPTS[FILE[name]]
    return zh if lang_of(lang_choice, T[name].get("vocal_language", "zh")) == "zh" else en


def detect_lang(q: str) -> str:
    """「自动」语言：先看是否明确要求英文/中文，再看输入用的是什么文字。"""
    if re.search(r"英文|英语|English|in english", q, re.I):
        return "en"
    if re.search(r"中文|华语|国语|普通话|粤语|Chinese|Mandarin", q, re.I):
        return "zh"
    return "zh" if re.search(r"[\u4e00-\u9fff]", q) else "en"


def chorus_excerpt(lyrics: str, max_lines: int = 8) -> str:
    """预览用：取第一个副歌（没有副歌就取开头一段），保留段落标签。"""
    blocks = re.split(r"\n(?=\[)", lyrics.strip())
    for b in blocks:
        if re.match(r"\[(Final )?Chorus", b, re.I) and len(b.splitlines()) > 1:
            lines = b.splitlines()
            return "\n".join(lines[: max_lines + 1])
    body = [b for b in blocks if len(b.splitlines()) > 1]
    return "\n".join((body[0] if body else lyrics).splitlines()[: max_lines + 1])
