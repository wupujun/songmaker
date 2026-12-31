"""Local singer and rhythm presets. The sequencer renders audio independently of ACE."""
import json
import subprocess
import threading
from uuid import uuid4

import gradio as gr
import numpy as np
from .config import DATA_DIR, OUT_DIR
from . import voice, jobs
from .util import FFMPEG

STORE = DATA_DIR / "designs.json"
LOCK = threading.RLock()
FIELDS = [
    ("性别", {"不限":"", "男声":"male","女声":"female","中性":"androgynous"}),
    ("年龄感", {"成熟":"mature","年轻":"youthful","沧桑":"weathered"}),
    ("音域", {"中音":"mid register","低音":"low register","高音":"high register"}),
    ("情绪", {"温柔":"tender","深情":"heartfelt","克制":"restrained","忧郁":"melancholic","欢快":"joyful","激昂":"passionate"}),
]
TRAITS = [("磁性","resonance",65),("沙哑","rasp",15),("明亮","brightness",45),
          ("气声","breathiness",20),("力度","power",45),("颤音","vibrato",20)]
STYLES = {"民谣":"acoustic folk","流行":"pop","摇滚":"rock","Chill Trap":"chill trap",
          "R&B":"R&B","爵士":"jazz","华尔兹":"waltz","电子舞曲":"EDM","雷鬼":"reggae"}
KITS = {"原声鼓":"acoustic drums","轻刷鼓":"brushed drums","电子鼓":"electronic kit","808":"808 drums"}
BASS = {"木贝斯":"upright bass","电贝斯":"electric bass","合成贝斯":"synth bass","808":"808 sub bass","无":"no bass"}


def presets(kind):
    with LOCK:
        return json.loads(STORE.read_text(encoding="utf8")).get(kind,{}) if STORE.exists() else {}


def save(kind, name, values):
    name = (name or "").strip()
    if not 1 <= len(name) <= 40:
        raise gr.Error("请填写 1–40 字的预设名称。")
    with LOCK:
        data = json.loads(STORE.read_text(encoding="utf8")) if STORE.exists() else {}
        data.setdefault(kind,{})[name] = values
        tmp = STORE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
        tmp.replace(STORE)
    return name


def vocal(v):
    head = " ".join(options[value] for (_,options),value in zip(FIELDS,v))
    parts = [head + " lead vocal"]
    for (_,trait,_),value in zip(TRAITS,v[4:]):
        level = ["no","subtle","moderate","strong","intense"][min(4,int(value)//21)]
        parts.append(f"{level} {trait}")
    return ", ".join(parts)


def count(meter):
    return {"4/4":16,"3/4":12,"6/8":12,"2/4":8}[meter]


def rhythm(v):
    bpm,meter,style,swing,kit,bass,verse,chorus,*rows = v
    prompt = f"{int(bpm)} BPM, {meter} {STYLES[style]}, {int(swing)}% swing, {KITS[kit]}, {BASS[bass]}"
    for part,desc in [("verse",verse),("chorus",chorus)]:
        if desc.strip():
            prompt += f", {part}: {desc.strip()}"
    for drum,row in zip(["kick","snare","hi-hat"],rows):
        hits = sorted(int(x) for x in row if int(x)<=count(meter))
        prompt += f", {drum} on 16th-note steps " + (" ".join(map(str,hits)) or "none")
    return prompt


def apply(cap,bpm,singer,beat):
    parts = []
    meta = {}
    for kind,key,fmt in [("singer",singer,vocal),("beat",beat,rhythm)]:
        if key:
            v = presets(kind).get(key)
            if not v:
                raise gr.Error("请重新选择预设。")
            meta[kind+"_design"] = dict(name=key,values=v)
            parts.append(fmt(v))
            if kind == "beat":
                bpm = v[0]
    if parts:
        meta["base_caption"] = cap
        cap = ". ".join(parts+[cap or ""])
    return cap,bpm,meta


def sequence(*v):
    bpm,meter,_,swing,kit,bass,_,_,*rows = v
    sr = 44100
    step = 15 / bpm
    n = count(meter)
    rng = np.random.default_rng(42)
    t = np.arange(int(sr*.45))/sr
    noise = rng.normal(size=len(t))
    tone = {"原声鼓":58,"轻刷鼓":70,"电子鼓":65,"808":48}[kit]
    sounds = [np.sin(2*np.pi*(tone*t+2*(1-np.exp(-65*t))))*np.exp(-t*(7 if kit=="808" else 15)),
              (.19*noise+.26*np.sin(1200*t))*np.exp(-t*(13 if kit=="轻刷鼓" else 25)),
              .1*np.diff(noise,prepend=0)*np.exp(-75*t)]
    if bass!="无":
        freq = {"木贝斯":82,"电贝斯":73,"合成贝斯":55,"808":41}[bass]
        sounds[0] += .42*np.sin(2*np.pi*freq*t)*np.exp(-5*t)
    out = np.zeros(round(sr*step*n*4))
    for row,sound in zip(rows,sounds):
        for k in map(int,row):
            if not 1<=k<=n:
                continue
            for bar in range(4):
                pos = n*bar+k-1 + (swing/50-1 if k%2==0 else 0)
                i = round(pos*sr*step)
                out[i:i+len(t)] += sound[:len(out)-i]
    if not np.any(out):
        raise gr.Error("请至少点亮一个鼓点。")
    return sr,(out*28000/np.max(np.abs(out))).astype(np.int16)


def sample(engine,lock,key,clone,lyrics,*v):
    if not (lyrics or "").strip():
        raise gr.Error("请填写两句试唱歌词。")
    try:
        with jobs.start("嗓音试听"):
            ref = voice.select(key)[2] if clone else None
            caption = vocal(v)+". Intimate acoustic pop, voice upfront, immediate singing, no intro"
            result = engine.generate(caption,"[Chorus]\n"+lyrics.strip(),90,15,"zh",seed=1267)
            path = result["path"]
            jobs.checkpoint()
            if ref:
                converted = OUT_DIR / (uuid4().hex+".mp3")
                with lock(), engine.lm_parked():
                    if voice.clone(path,converted,0,ref).returncode:
                        raise gr.Error("试听换声失败，请检查录音。")
                path = str(converted)
            jobs.checkpoint()
            dest = OUT_DIR / (uuid4().hex+".wav")
            subprocess.run([FFMPEG,"-v","error","-i",path,"-af","atrim=start=1:end=11,asetpts=PTS-STARTPTS,apad=whole_dur=10,afade=t=out:st=9.8:d=0.2","-t","10",str(dest)],check=True)
            return str(dest)
    except (jobs.Busy,jobs.Cancelled,ValueError) as e:
        raise gr.Error(str(e)) from None


def picker(kind,label):
    return gr.Dropdown(choices=list(presets(kind)), value=None, label=label, interactive=True)


def bind(kind, fields, target, bpm=None):
    with gr.Row():
        saved = picker(kind,"载入已有预设")
        name = gr.Textbox(label="预设名称",placeholder="同名保存会更新原预设")
        btn = gr.Button("保存并用于创作",variant="primary")
    msg = gr.Markdown()
    def load(key):
        if not key:
            return ("",*[gr.skip() for _ in fields])
        values=presets(kind)[key]
        if kind=="beat":
            steps=[str(i+1) for i in range(count(values[1]))]
            values[-3:]=[gr.update(choices=steps,value=row) for row in values[-3:]]
        return (key,*values)
    def store(label,*values):
        key=save(kind,label,values)
        opts=dict(choices=list(presets(kind)),value=key)
        return (gr.update(**opts),gr.update(**opts),"已选用于创作 · "+key,*([values[0]] if bpm is not None else []))
    saved.input(load,saved,[name,*fields])
    btn.click(store,[name,*fields],[saved,target,msg]+([bpm] if bpm is not None else []))


def singers(engine,lock,manager,target):
    gr.Markdown("### 嗓音设计器\n用固定伴奏风格和种子试唱。保存的是 AI 演唱风格，参考录音可在创作页另选。")
    fields=[]
    with gr.Row():
        for label,options in FIELDS:
            fields.append(gr.Dropdown(list(options),value=next(iter(options)),label=label,min_width=130))
    for start in (0,3):
        with gr.Row():
            for label,_,default in TRAITS[start:start+3]:
                fields.append(gr.Slider(0,100,value=default,step=1,label=label,min_width=185))
    bind("singer",fields,target)
    with gr.Row():
        lyrics=gr.Textbox(label="中文试唱歌词",lines=2,value="晚风吹过旧街道\n我还记得你的微笑")
        with gr.Column():
            clone=gr.Checkbox(label="叠加当前录音换声（仅试听）")
            btn=gr.Button("试唱 10 秒",variant="primary")
    audio=gr.Audio(label="试唱片段",interactive=False)
    def run(key,enabled,text,*settings):
        return sample(engine,lock,key,enabled,text,*settings)
    btn.click(run,[manager,clone,lyrics,*fields],audio,concurrency_limit=None,api_name="singer_preview")


def beats(target,bpm):
    gr.Markdown("### 节奏设计器\n每格一个十六分音符。试听精确播放四小节鼓点，正式作曲按节奏描述引导，鼓点可能有变化。")
    with gr.Row():
        speed=gr.Slider(40,220,value=90,step=1,label="BPM")
        meter=gr.Radio(["4/4","3/4","6/8","2/4"],value="4/4",label="拍号")
        swing=gr.Slider(50,75,value=50,step=1,label="Swing % · 50 为直拍")
    with gr.Row():
        menus=[gr.Dropdown(list(d),value=next(iter(d)),label=l,min_width=155)
               for d,l in [(STYLES,"律动"),(KITS,"鼓组"),(BASS,"低音")]]
    with gr.Row():
        verse=gr.Textbox(label="主歌律动",value="sparse, gentle pulse")
        chorus=gr.Textbox(label="副歌律动",value="full backbeat, open hi-hats")
    rows=[]
    steps=[str(i) for i in range(1,17)]
    for label,hits in [("底鼓",[1,9]),("军鼓",[5,13]),("踩镲",range(1,17,2))]:
        rows.append(gr.CheckboxGroup(steps,value=list(map(str,hits)),label=label,elem_classes="drum-row"))
    def resize(m,*groups):
        valid=steps[:count(m)]
        return [gr.update(choices=valid,value=[x for x in row if x in valid]) for row in groups]
    meter.change(resize,[meter,*rows],rows)
    fields=[speed,meter,menus[0],swing,*menus[1:],verse,chorus,*rows]
    with gr.Row():
        btn=gr.Button("试听四小节")
        audio=gr.Audio(label="鼓组与低音示意",interactive=False)
    btn.click(sequence,fields,audio)
    bind("beat",fields,target,bpm)
    target.input(lambda key: presets("beat")[key][0] if key else gr.skip(),target,bpm)

CSS = """
.drum-row .wrap:has(input[type=checkbox]) {display:grid!important; grid-template-columns:repeat(16,minmax(0,1fr));gap:5px!important}
.drum-row label:has(input[type=checkbox]) {position:relative;justify-content:center!important;padding:10px 0!important;border-radius:6px!important;cursor:pointer}
.drum-row label:has(input[type=checkbox]):nth-child(4n+1) {border-left:2px solid #9684eb!important}
.drum-row label:has(input:checked) {background:#6147c8!important;color:white!important}
.drum-row input[type=checkbox] {position:absolute;opacity:0}
.drum-row label:focus-within {outline:2px solid #bcadff}
@media(max-width:850px){.drum-row .wrap:has(input[type=checkbox]){grid-template-columns:repeat(8,minmax(0,1fr))}}
"""
