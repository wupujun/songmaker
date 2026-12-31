"""Local ACE-Step analysis and reusable song settings."""
import re
import hashlib
import subprocess
import tempfile
import numpy as np
import json
import time
from pathlib import Path
from uuid import uuid4
import gradio as gr
from . import jobs, resing
from .config import DATA_DIR
from .util import clean_title, with_ticker, FFMPEG


def measure(path, estimate):
    # Decode a bounded mono stream, refine the model's BPM only near its estimate.
    raw=subprocess.check_output([FFMPEG,"-v","error","-i",str(path),"-t","481","-vn","-ac","1","-ar","8000","-f","s16le","-"],timeout=90)
    x=np.frombuffer(raw,dtype="<i2")
    seconds=len(x)/8000
    if seconds>480.1:
        raise gr.Error("超过 480 秒，请先截取要参考的部分。")
    result=dict(duration=round(seconds,3))
    if not estimate or seconds<15:
        return result
    bpm=float(estimate)
    frames=np.lib.stride_tricks.sliding_window_view(x,512)[::160]
    bands=[]
    for part in np.array_split(frames,max(1,len(frames)//512)):
        bands.append(np.log1p(abs(np.fft.rfft(part*np.hanning(512)))))
    flux=np.maximum(0,np.diff(np.vstack(bands),axis=0)).mean(axis=1)
    spectrum=abs(np.fft.rfft(flux-flux.mean(),65536))
    grid=np.fft.rfftfreq(65536,1/50)*60
    near=np.where(abs(grid-bpm)<=2)[0]
    if near.size:
        best=near[spectrum[near].argmax()]
        if spectrum[best]>4*np.median(spectrum[near]):
            result["bpm"]=round(grid[best])
    return result


def read(key):
    if not key or not re.fullmatch(r"[A-Za-z0-9_-]+",key) or key not in catalog():
        raise gr.Error("请先提取歌曲，或选择已经保存的分析。")
    return json.loads((ROOT/(key+".json")).read_text(encoding="utf8"))


def source(key):
    digest=read(key).get("sha256","")
    if re.fullmatch("[0-9a-f]{64}",digest):
        path=ROOT/"sources"/digest
        if path.is_file():
            return path
    raise gr.Error("此分析没有原曲音频，请在「按歌写歌」重新上传同一文件。")


def options(key,bpm=None,seconds=None,follow=False,strength=1.0):
    if not key:
        return {}
    record=read(key)
    ace=record["ace"]
    measured=record.get("measured",{})
    meter=str(ace.get("timesignature") or "").split("/")[0]
    opts=dict(keyscale=ace.get("keyscale") or "",timesignature=meter if meter in ("2","3","4","6") else "",
              use_cot_caption=False,use_cot_language=False,use_cot_metas=False)
    if follow:
        speed=measured.get("bpm") or ace.get("bpm")
        duration=round(measured.get("duration") or ace.get("duration") or 0)
        if not record.get("codes"):
            raise gr.Error("旧记录没有节奏编码，请重新上传分析。")
        if (speed and bpm!=speed) or seconds!=duration:
            raise gr.Error("跟随原曲需要保持原速和原时长。修改参数后请取消勾选。")
        if strength:
            opts.update(audio_codes=record["codes"],audio_cover_strength=float(strength),thinking=False)
    return opts

ROOT = DATA_DIR / "analyses"

def catalog():
    items = {}
    for path in sorted(ROOT.glob("*.json"), key=lambda p:p.stat().st_mtime, reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf8"))
            ace = record["ace"]
            caption = ace["caption"].strip()
            if not caption:
                continue
            name = record.get("name") or path.stem
            bpm = record.get("measured",{}).get("bpm") or ace.get("bpm")
            items[path.stem] = (name,caption,bpm,ace.get("keyscale"),ace.get("timesignature"))
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            continue
    return items


def choices():
    return [(v[0],k) for k,v in catalog().items()]


def load(key):
    if not key:
        return "",None,"","",180
    if key not in (items:=catalog()):
        raise gr.Error("找不到风格，请重新选择。")
    name,cap,bpm,scale,meter = items[key]
    if str(meter) in ("2","3","4"):
        meter = f"{meter}/4"
    hints = " · ".join(str(s) for s in (scale,meter) if s)
    record=read(key)
    ace=record["ace"]
    words=ace.get("lyrics") or ""
    seconds=round(record.get("measured",{}).get("duration") or ace.get("duration") or 180)
    note=f"{hints} · {ace.get('language') or '语言未知'} · {seconds} 秒"
    note+=" · 请校对歌词" if words else " · 未识别到歌词，可手动填写或重新分析"
    if record.get("check"):
        note+=" · "+record["check"]
    return (f"{hints}. {cap}" if hints else cap),bpm,note,words,max(30,min(seconds,480))


def save(key,record):
    ROOT.mkdir(exist_ok=True,parents=True)
    tmp=ROOT/(key+".tmp")
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(ROOT/(key+".json"))


def listen(path,ace,room):
    """用听写模型写下实际唱的词，替换音乐模型猜的歌词。返回要合并到记录里的内容。"""
    words=resing.recognise(path,room) if (ace.get("language") or "zh") in ("zh","yue","unknown") else ""
    if not resing.phrases(words):
        return dict(check="歌词未独立核对")
    return dict(ace=ace|dict(lyrics=words),heard=True,check="歌词是听写的，可能有同音错字")


def analyze(engine,lock,path,file="",room=None):
    """room() 返回占用显卡、并留出听写模型所需显存的上下文。"""
    room=room or lock
    if not path or not Path(path).is_file():
        raise gr.Error("请先上传一首参考歌曲。")
    if not engine:
        raise gr.Error("请启动完整音乐引擎。")
    def run():
        from acestep.inference import understand_music
        with open(path,"rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        import shutil
        folder=ROOT/"sources"
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/digest).exists():
            tmp=folder/(uuid4().hex+".tmp")
            shutil.copyfile(path,tmp)
            tmp.replace(folder/digest)
        for key in sorted(catalog(),key=lambda k:len(k)):
            old=read(key)
            if old.get("sha256")==digest and old.get("codes") and old["ace"].get("lyrics"):
                if old.get("check") and not old.get("heard"):  # 旧版识别的歌词不可靠
                    save(key,old|listen(path,old["ace"],room))
                return key
        with lock():
            with tempfile.TemporaryDirectory() as tmp:  # soundfile 打不开有些带封面的 MP3，ffmpeg 可以
                wav=Path(tmp)/"song.wav"
                subprocess.run([FFMPEG,"-v","error","-i",str(path),"-vn","-ar","48000","-ac","2",str(wav)],check=False)
                codes=engine.dit.convert_src_audio_to_codes(str(wav)) if wav.exists() else ""
            if not codes or not codes.startswith("<|audio_code_"):
                raise gr.Error("无法识别音频，请换一份有声音的 MP3 或 WAV。")
            jobs.checkpoint()
            with jobs.interruptible(engine.llm.llm):
                r=understand_music(engine.llm,codes,temperature=0.3)
            jobs.checkpoint()
            if not r.success or not (r.caption or "").strip():
                raise gr.Error("未提取到风格，请尝试截取有代表性的片段。")
            ace={k:getattr(r,k,None) for k in ("caption","bpm","duration","keyscale","language","timesignature","lyrics")}
            measured=measure(path,r.bpm)
        found=dict(ace=ace,codes=codes,measured=measured,sha256=digest)
        return found|listen(path,ace,room)
    for item in with_ticker(run,"正在听写歌词，提取曲风和速度…",60,time.time()):
        if isinstance(item,str) and re.fullmatch(r"[a-z0-9_-]+",item):
            yield gr.update(choices=choices(),value=item),*load(item)
        elif isinstance(item,str):
            yield gr.skip(),gr.skip(),gr.skip(),item,gr.skip(),gr.skip()
        else:
            jobs.saving()
            key=uuid4().hex
            name=(clean_title(Path(path).stem) or "参考曲")+time.strftime(" · %m%d %H:%M:%S")
            save(key,dict(name=name,file=file or Path(path).name,**item))
            yield gr.update(choices=choices(),value=key),*load(key)
