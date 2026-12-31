"""把一首歌的人声换成参考声音：Demucs 拆人声 → Seed-VC 歌声转换 → 混回伴奏。
在 Seed-VC 的 .venv 里运行（它也装了 demucs），工作目录 = Seed-VC 源码目录。
用法: clone_sing.py 歌曲 参考声音 输出.mp3 [音高半音数] [扩散步数]"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

song, ref, out = sys.argv[1:4]
shift = int(sys.argv[4]) if len(sys.argv) > 4 else 0
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 20
SEEDVC = os.getcwd()
PY = sys.executable
FF = shutil.which("ffmpeg") or os.path.expanduser("~/.local/bin/ffmpeg")


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"FAILED {cmd[:3]}:\n{r.stderr[-2000:]}")


t = time.time()
tmp = tempfile.mkdtemp(prefix="clone_")
try:
    refwav = os.path.join(tmp, "ref.wav")  # 参考声音：单声道 44.1k，去首尾静音，最多 25 秒
    run([FF, "-y", "-i", ref, "-ac", "1", "-ar", "44100", "-af",
         "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse",
         "-t", "25", refwav])
    run([PY, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-d", "cuda:0", "-o", tmp, song])
    vocals = glob.glob(f"{tmp}/htdemucs/*/vocals.wav")[0]
    inst = glob.glob(f"{tmp}/htdemucs/*/no_vocals.wav")[0]
    print(f"[1/3] 人声分离完成 {time.time() - t:.0f}s", flush=True)
    vcdir = os.path.join(tmp, "vc")
    run([PY, "inference.py", "--source", vocals, "--target", refwav, "--output", vcdir, "--diffusion-steps", str(steps),
         "--f0-condition", "True", "--auto-f0-adjust", "False", "--semi-tone-shift", str(shift), "--fp16", "True"],
        cwd=SEEDVC)
    vc = glob.glob(f"{vcdir}/*.wav")[0]
    print(f"[2/3] 音色转换完成 {time.time() - t:.0f}s", flush=True)
    inst_f = f"rubberband=pitch={2 ** (shift / 12):.6f}," if shift else ""  # 伴奏跟人声一起变调
    run([FF, "-y", "-i", vc, "-i", inst, "-filter_complex",
         f"[0:a]aresample=48000,volume=1.1[v];[1:a]aresample=48000,{inst_f}anull[i];"
         "[v][i]amix=inputs=2:normalize=0,alimiter=limit=0.95", "-ac", "2", "-b:a", "192k", out])
    print(f"[3/3] 混音完成，总用时 {time.time() - t:.0f}s -> {out}", flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
