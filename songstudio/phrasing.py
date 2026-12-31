"""Match separated lead-vocal onsets, keeping the accompaniment on its own clock."""
import os
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4
import numpy as np
import soundfile as sf
from . import jobs, records
from .config import SEEDVC_DIR, OUT_DIR
from .gpu import freest_gpu
from .util import FFMPEG


def split(path, folder):
    folder.mkdir()
    src=folder/"input.wav"
    subprocess.run([FFMPEG,"-loglevel","error","-i",str(path),"-vn","-ar","44100","-ac","2",str(src)],check=True)
    subprocess.run([str(SEEDVC_DIR/".venv/bin/python"),"-m","demucs","--two-stems=vocals",
                    "-n","htdemucs","-d","cuda:0","-o",str(folder),str(src)],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=freest_gpu()),check=True)
    jobs.checkpoint()
    return folder/"htdemucs"/"input"


def envelope(path):
    a,sr=sf.read(path,dtype="float32",always_2d=True)
    hop=sr//100
    power=np.mean(a[:len(a)//hop*hop].reshape(-1,hop*a.shape[1])**2,axis=1)
    return np.sqrt(np.convolve(power,np.ones(5)/5,"same"))


def onsets(env, times):
    floor=np.percentile(env,90)*0.04
    out=[]
    for j,t in enumerate(times):
        start=max(0,t-1.3,(times[j-1]+t)/2 if j else 0)
        stop=min(t+1.1,(times[j+1]+t)/2 if j+1<len(times) else t+1.1)
        i=np.arange(max(18,int(start*100)),min(len(env)-14,int(stop*100)))
        if not len(i):
            raise ValueError("歌词时间戳超出录音范围，请检查分段。")
        after=np.mean([env[i+k] for k in (2,5,8,12)],axis=0)
        before=np.mean([env[i-k] for k in (4,8,12,16)],axis=0)
        score=(after-before)/(before+floor+1e-7)*np.exp(-abs(i/100-t)/.65)
        good=(after>floor*1.8)&(score>.35)
        out.append(float(i[np.argmax(np.where(good,score,-1))]/100) if good.any() else None)
    return out


def local_delay(source, target, onset):
    """Positive lag means the generated singer entered early."""
    start=max(0,round((onset-0.8)*100))
    stop=min(len(source),len(target),round((onset+1.8)*100))
    if stop-start<65:
        return None
    a=source[start:stop]
    if a.max()<1e-5:
        return None
    a=np.log1p(100*a/a.max())
    a-=a.mean()
    candidates=[]
    for lag in range(-55,56):
        if start+lag<0 or stop+lag>len(target):
            continue
        b=target[start+lag:stop+lag]
        b=np.log1p(100*b/max(b.max(),1e-6))
        b-=b.mean()
        corr=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8)
        candidates.append((corr-.35*abs(lag)/55,lag))
    score,lag=max(candidates)
    return lag/100 if score>.23 else None


def align(src, ref, rows, amount, output, reference_rows=None):
    if not rows:
        raise ValueError("未获得逐句时间戳，请检查歌词或将唱词对齐度设为 0。")
    times=[t for t,_ in rows]
    src_env=envelope(src)
    ref_env=envelope(ref)
    anchors=[t for t,_ in reference_rows] if reference_rows and len(reference_rows)==len(rows) else times
    original=onsets(ref_env,anchors)
    new=onsets(src_env,times)
    data,sr=sf.read(src,dtype="float32",always_2d=True)
    bounds=[(0,0)]
    lrc=[]
    shifts=[]
    for (t,line),a,b in zip(rows,new,original):
        offset=local_delay(src_env,ref_env,t)
        valid=offset is not None and (a is not None or b is not None)
        if valid:
            if a is not None and b is not None and abs(b-a-offset)<.10:
                pass
            elif b is not None:
                a=b-offset
            else:
                b=a+offset
        else:
            a=t
        dest=a+(b-a)*amount if valid else t
        x,y=round(a*sr),round(dest*sr)
        dx,dy=x-bounds[-1][0],y-bounds[-1][1]
        if valid and dx>sr*.15 and .75<dy/dx<1.33 and max(x,y)<len(data)-sr*.2:
            bounds.append((x,y))
            shifts.append(round((dest-a)*1000))
        else:
            dest=t
        cs=round(100*dest)
        lrc.append(f"[{cs//6000:02}:{cs//100%60:02}.{cs%100:02}]{line}")
    if not shifts:
        raise ValueError("没有可靠的起唱点，请检查参考人声，或将对齐度设为 0。")
    bounds.append((len(data),len(data)))
    # Preserve pitch. Overlap both sides of each anchor to avoid seams.
    result=np.zeros_like(data)
    for (x,y),(end,stop) in zip(bounds,bounds[1:]):
        jobs.checkpoint()
        ratio=(end-x)/(stop-y)
        left=min(1323,y,int(x/ratio))
        right=min(1323,len(data)-stop,int((len(data)-end)/ratio))
        part=data[x-round(left*ratio):end+round(right*ratio)]
        n=stop-y+left+right
        if abs(ratio-1)>1e-5:
            fmt=["-f","f32le","-ar",str(sr),"-ac","2"]
            buf=subprocess.check_output([FFMPEG,"-v","error",*fmt,"-i","-","-af",f"rubberband=tempo={ratio:.9f}",*fmt,"-"],
                                        input=part.tobytes())
            part=np.frombuffer(buf,np.float32).reshape(-1,2)
        part=np.pad(part[:n],((0,max(0,n-len(part))),(0,0)))
        if left:
            part[:left*2]*=np.linspace(0,1,left*2)[:,None]
        if right:
            part[-right*2:]*=np.linspace(1,0,right*2)[:,None]
        result[y-left:stop+right]+=part
    sf.write(output,result,sr,subtype="FLOAT")
    return "\n".join(lrc),dict(matched=len(shifts),total=len(rows),shift_ms=shifts)


def locked_voice(source, donor, out):
    """Keep the original articulation clock. Donor supplies only spectral colour."""
    from scipy.signal import welch, resample_poly, firwin2, fftconvolve
    from scipy.ndimage import gaussian_filter1d
    from math import gcd
    def spectrum(path):
        a,rate=sf.read(path,dtype="float32",always_2d=True)
        x=a.mean(axis=1)
        if rate!=44100:
            g=gcd(rate,44100)
            x=resample_poly(x,44100//g,rate//g)
        if len(x)<4096 or np.max(abs(x))<.0001:
            raise ValueError("没有可用的人声，无法锁定唱词。")
        f,p=welch(x,44100,nperseg=2048)
        db=10*np.log10(np.maximum(p,p.max()*1e-8))
        return gaussian_filter1d(db,6)
    colour=spectrum(donor)-spectrum(source)
    colour-=np.median(colour[9:280])
    colour=np.clip(colour,-10,10)
    colour[:5]=0
    colour[650:]=0
    taps=firwin2(257,np.linspace(0,1,len(colour)),10**(colour/20)).astype("float32")
    # Symmetric FIR, 128-sample delay compensated. Preserve the energy of every
    # 5 ms slice independently, including pauses. No sampled donor audio is mixed in.
    peak=0.0
    frames=0
    with sf.SoundFile(source) as src, sf.SoundFile(out,"w",src.samplerate,src.channels,subtype="FLOAT") as dst:
        if src.samplerate!=44100:
            raise ValueError("分轨采样率错误。")
        step=220
        for start in range(0,len(src),step*1000):
            jobs.checkpoint()
            left=min(start,128)
            src.seek(start-left)
            n=min(step*1000,len(src)-start)
            block=src.read(n+left+128,dtype="float32",always_2d=True)
            x=block[left:left+n]
            y=fftconvolve(block,taps[:,None],mode="same",axes=0)[left:left+n]
            idx=np.arange(0,n,step)
            def energy(z):
                return np.add.reduceat(np.sum(z*z,axis=1,dtype=np.float64),idx)
            before=energy(x)
            gains=np.sqrt(before/np.maximum(energy(y),1e-25))
            y*=np.repeat(gains,step)[:n,None]
            err=np.max(np.abs(np.sqrt(energy(y))-np.sqrt(before)))
            peak=max(peak,float(err))
            if not np.isfinite(err) or err>1e-4:
                raise ValueError("人声时间包络核对失败，未发布作品。")
            dst.write(y)
            frames+=n
    if sf.info(out).frames!=sf.info(source).frames:
        raise ValueError("人声长度校验失败。")
    return dict(mode="source_clock",sample_rate=44100,samples=frames,energy_step_samples=step,
                max_frame_norm_error=peak,colour_db=colour[::16].tolist())


def render(source, song, amount, keep, reference_lrc="", profile=None):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        old=split(source,folder/"old")
        new=split(song,folder/"new")
        lead=new/"vocals.wav"
        backing=(old if keep else new)/"no_vocals.wav"
        lrc=records.lrc(song)
        info={}
        if amount==1:
            out=folder/"locked.wav"
            info=locked_voice(old/"vocals.wav",profile or lead,out)
            lead=out
            lrc=reference_lrc or lrc
        elif amount:
            out=folder/"aligned.wav"
            lrc,info=align(lead,old/"vocals.wav",records.timings(lrc),amount,out,records.timings(reference_lrc))
            lead=out
        dest=OUT_DIR/(uuid4().hex+".mp3")
        first,second=(lead,backing) if amount==1 else (backing,lead)
        subprocess.run([FFMPEG,"-v","error","-i",str(first),"-i",str(second),
                        "-filter_complex","amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=false:latency=true",
                        "-b:a","256k",str(dest)],check=True)
        records.write(dest,dict(records.read(song),alignment=info))
        if records.timings(lrc):
            records.save_lrc(dest,lrc)
        return str(dest),info
