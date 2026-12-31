"""显卡查询与分工（只调用 nvidia-smi，不依赖 torch）。

运行 `python -m songstudio.gpu` 会打印启动时应使用的 CUDA_VISIBLE_DEVICES：
进程内 cuda:0 放 ACE-Step 主模型（DiT+VAE，约 6GB），cuda:1 放 5Hz 语言模型（约 7GB）。
实测语言模型是最大瓶颈，放在算力更强（compute capability 更高）的卡上快约 20%。
"""
import subprocess
import sys
import threading

DIT_NEED_MB = 6500
LM_NEED_MB = 7500

# 全局显卡锁：同一时间只允许一个任务用 GPU。
# ⚠️ 只在最外层任务函数里加锁，不要给 ACE-Step 内部方法（service_generate / tiled_decode 等）加锁：
#    它们会在内部新开线程运行，锁住会死锁（已踩过坑）。也不要让两个任务同时调用 LLM，会出 NaN 并污染 CUDA 上下文。
GPU_LOCK = threading.Lock()


def query():
    """返回 [{index, name, free, total, cc}]，失败返回 []。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.strip().splitlines():
        i, name, free, total, cc = [x.strip() for x in line.split(",")]
        gpus.append({"index": int(i), "name": name, "free": int(free), "total": int(total), "cc": float(cc)})
    return gpus


def freest_gpu() -> str:
    g = query()
    return str(max(g, key=lambda x: x["free"])["index"]) if g else "0"


def plan(gpus=None):
    """返回 (CUDA_VISIBLE_DEVICES, 说明)。顺序 = (DiT 卡, LM 卡)。"""
    gpus = gpus if gpus is not None else query()
    if len(gpus) < 2:
        return ("0", "单显卡：主模型和语言模型都在 GPU0")
    fast = max(gpus, key=lambda x: (x["cc"], x["free"]))
    other = [g for g in gpus if g is not fast][0]
    if fast["free"] >= LM_NEED_MB and other["free"] >= DIT_NEED_MB:
        dit, lm = other, fast
        why = "语言模型放在更快的卡上"
    else:  # 显存不够时：主模型放空闲最多的卡
        dit, lm = sorted(gpus, key=lambda x: -x["free"])[:2]
        why = "显存紧张，主模型放在空闲显存最多的卡上"
    desc = (f"主模型 → GPU{dit['index']} {dit['name']}（空闲 {dit['free']}MB）；"
            f"语言模型 → GPU{lm['index']} {lm['name']}（空闲 {lm['free']}MB）；{why}")
    return (f"{dit['index']},{lm['index']}", desc)


if __name__ == "__main__":
    vis, desc = plan()
    if "--explain" in sys.argv:
        print(desc, file=sys.stderr)
    print(vis)
