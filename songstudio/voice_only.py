"""Convert just the vocal stem. The backing never goes through a generator."""
from pathlib import Path
import os
import subprocess
import tempfile
import numpy as np
import soundfile as sf
from . import jobs, phrasing
from .config import CFG, SEEDVC_DIR
from .gpu import freest_gpu
from .util import FFMPEG


def match_clock(original, converted, sr):
    # Seed-VC pads to a mel frame. Never stretch a whole performance to fit it.
    n=len(original)
    if abs(len(converted)-n)>sr*.12:
        raise ValueError("换声长度偏差过大，请检查原曲。")
    y=np.pad(converted[:n],(0,max(0,n-len(converted))))
    step=round(sr*.005)
    idx=np.arange(0,n,step)
    def rms(x):
        return np.sqrt(np.add.reduceat(x.astype(np.float64)**2,idx)/np.diff(np.r_[idx,n]))
    a=rms(original)
    b=rms(y)
    if min(a.max(),b.max())<.0001:
        raise ValueError("未检测到有效人声。")
    active=a>a.max()*.04
    if not active.any() or np.any((b<1e-7)&active):
        raise ValueError("换声有缺失，无法匹配原唱。")
    # Interpolate gain in time to avoid abrupt 5 ms gain steps.
    centres=(idx+np.minimum(idx+step,n)-1)/2
    gain=np.minimum(a/np.maximum(b,1e-7),20)
    for i in range(0,n,441000):
        j=min(n,i+441000)
        y[i:j]*=np.interp(np.arange(i,j),centres,gain)
    y[np.repeat(a==0,step)[:n]]=0
    c=rms(y)
    corr=float(np.corrcoef(a,c)[0,1])
    if not np.isfinite(corr) or corr<.95:
        raise ValueError("换声后人声强弱与原唱偏差过大，未保存。")
    return y,dict(mode="seed_vc",samples=n,sample_rate=sr,energy_step_samples=step,
                  envelope_correlation=corr,raw_samples=len(converted))


def convert(source, profile, out):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        stems=phrasing.split(source,root/"split")
        target=root/"target.wav"
        subprocess.run([FFMPEG,"-v","error","-i",str(profile),"-ac","1","-ar","44100",
                        "-af","silenceremove=start_periods=1:start_threshold=-45dB",
                        "-t","20",str(target)],check=True)
        cmd=[str(SEEDVC_DIR/".venv/bin/python"),"inference.py","--source",str(stems/"vocals.wav"),
             "--target",str(target),"--output",str(root/"vc"),"--diffusion-steps",
             str(CFG.get("voice",{}).get("diffusion_steps",20)),"--f0-condition","True",
             "--auto-f0-adjust","False","--semi-tone-shift","0","--fp16","True"]
        subprocess.run(cmd,cwd=SEEDVC_DIR,env=dict(os.environ,CUDA_VISIBLE_DEVICES=freest_gpu(),
                       PATH=os.path.expanduser("~/.local/bin:")+os.environ["PATH"]),check=True)
        jobs.checkpoint()
        old,sr=sf.read(stems/"vocals.wav",dtype="float32",always_2d=True)
        new,rate=sf.read(next((root/"vc").glob("*.wav")),dtype="float32",always_2d=True)
        if sr!=rate or sr!=44100:
            raise ValueError("分轨采样率不一致。")
        lead,info=match_clock(old.mean(axis=1),new.mean(axis=1),sr)
        sf.write(root/"lead.wav",lead,sr,subtype="FLOAT")
        subprocess.run([FFMPEG,"-v","error","-i",str(stems/"no_vocals.wav"),"-i",str(root/"lead.wav"),
                        "-filter_complex","[1:a]pan=stereo|c0=c0|c1=c0[v];[0:a][v]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.97:level=false:latency=true",
                        "-b:a","320k",str(out)],check=True)
        return info
