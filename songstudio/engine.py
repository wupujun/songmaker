"""ACE-Step 1.5 作曲引擎：加载模型、完整生成、预览生成。需要 torch（运行在 ACE-Step 的 .venv 里）。

显卡约定（由 scripts/start.sh 通过 CUDA_VISIBLE_DEVICES 安排）：进程内 cuda:0 = 主模型 DiT+VAE，cuda:1 = 5Hz 语言模型。
⚠️ 不要把 DiT 直接放到 "cuda:1"：ACE-Step 部分代码默认 DiT 在第一块卡上，会报 "CUDA driver error: device not ready"。
"""
import contextlib
import os
import sys
import threading
import time
from . import records, jobs

from .config import ACE_DIR, CFG, OUT_DIR

sys.path.insert(0, str(ACE_DIR))
import torch  # noqa: E402
from acestep.handler import AceStepHandler  # noqa: E402
from acestep.inference import GenerationConfig, GenerationParams, generate_music  # noqa: E402
from acestep.llm_inference import LLMHandler  # noqa: E402

MCFG, GCFG = CFG["models"], CFG["generation"]

# 全局显卡锁：同一时间只允许一个任务用 GPU。
# ⚠️ 只在最外层任务函数里加锁，不要给 ACE-Step 内部方法（service_generate / tiled_decode 等）加锁：
#    它们会在内部新开线程运行，锁住会死锁（已踩过坑）。也不要让两个任务同时调用 LLM，会出 NaN 并污染 CUDA 上下文。
GPU_LOCK = threading.Lock()


class Engine:
    def __init__(self):
        self.dit = None
        self.llm = None
        self.ready = False

    @jobs.alone()
    def load(self):
        t = time.time()
        lm_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        self.dit = AceStepHandler()
        self.dit.initialize_service(project_root=str(ACE_DIR), config_path=MCFG["ace_config"], device="cuda")
        self.llm = LLMHandler()
        status, ok = self.llm.initialize(checkpoint_dir=str(ACE_DIR / "checkpoints"), lm_model_path=MCFG["ace_lm"],
                                         backend=MCFG.get("ace_backend", "pt"), device=lm_device)
        if not ok:
            raise RuntimeError(f"语言模型加载失败：{status[:300]}")
        print(f"[engine] 模型加载完成 {time.time() - t:.0f}s（DiT: {torch.cuda.get_device_name(0)}，"
              f"LM: {torch.cuda.get_device_name(int(lm_device[-1]))}）", flush=True)
        if MCFG.get("warmup", True):
            t = time.time()
            self._generate(caption="warmup", lyrics="[Instrumental]", bpm=100, duration=10, lang="en",
                           thinking=False, save_dir=str(OUT_DIR / "_warmup"))
            print(f"[engine] 预热完成 {time.time() - t:.0f}s", flush=True)
        self.ready = True

    def _generate(self, caption, lyrics, bpm, duration, lang, seed=None, thinking=True, lm_cfg_scale=None,
                  save_dir=None, reference_opts=None):
        opts=dict(reference_opts or {})
        original=opts.pop("_alignment_source",None)
        ref_lrc=""
        params = GenerationParams(caption=caption, lyrics=lyrics, bpm=int(bpm) if bpm else None,
                                  duration=float(duration), vocal_language=lang, thinking=opts.pop('thinking',thinking), **opts,
                                  **({"seed": int(seed)} if seed is not None else {}),
                                  **({"lm_cfg_scale": lm_cfg_scale} if lm_cfg_scale is not None else {}))
        conf = GenerationConfig(batch_size=1, audio_format="mp3",
                                **({"use_random_seed": False, "seeds": [int(seed)]} if seed is not None else {}))
        with GPU_LOCK:
            with jobs.interruptible(self.llm.llm):
                for _ in range(20):  # batch work needs a moment to leave the GPU
                    r = generate_music(self.dit, self.llm, params, conf, save_dir=save_dir or str(OUT_DIR))
                    if r.success or "Insufficient free VRAM" not in str(getattr(r, "error", "")):
                        break
                    jobs.checkpoint()
                    time.sleep(3)
            jobs.checkpoint()
            lrc = ""
            if r.success and thinking and lyrics:
                try:
                    extra = r.extra_outputs
                    result = self.dit.get_lyric_timestamp(
                        pred_latent=extra["pred_latents"][:1],
                        encoder_hidden_states=extra["encoder_hidden_states"][:1],
                        encoder_attention_mask=extra["encoder_attention_mask"][:1],
                        context_latents=extra["context_latents"][:1],
                        lyric_token_ids=extra["lyric_token_idss"][:1],
                        total_duration_seconds=float(duration), vocal_language=lang,
                        inference_steps=params.inference_steps, seed=42)
                    if result.get("success"):
                        lrc = result.get("lrc_text") or ""
                    if original and lrc:
                        with torch.inference_mode(), self.dit._load_model_context("vae"):
                            audio=self.dit.process_src_audio(str(original))
                            latent=self.dit._encode_audio_to_latents(audio).unsqueeze(0)
                            n=extra["pred_latents"].shape[1]
                            latent=torch.nn.functional.pad(latent[:,:n],(0,0,0,max(0,n-latent.shape[1])))
                        aligned=self.dit.get_lyric_timestamp(
                            pred_latent=latent,
                            encoder_hidden_states=extra["encoder_hidden_states"][:1],
                            encoder_attention_mask=extra["encoder_attention_mask"][:1],
                            context_latents=extra["context_latents"][:1],
                            lyric_token_ids=extra["lyric_token_idss"][:1],
                            total_duration_seconds=float(duration),vocal_language=lang,
                            inference_steps=params.inference_steps,seed=42)
                        if aligned.get("success"):
                            ref_lrc=aligned.get("lrc_text") or ""
                except Exception as exc:
                    print("[lyrics] alignment unavailable:", exc)
            torch.cuda.empty_cache()
        if not r.success or not r.audios or not r.audios[0].get("path"):
            raise RuntimeError(f"生成失败：{getattr(r, 'error', '') or '未知错误'}")
        a = r.audios[0]
        actual_seed = (a.get("params") or {}).get("seed", seed)
        if thinking:
            records.write(a["path"], records.new(
                kind="预览" if save_dir else "AI 原唱", caption=caption, lyrics=lyrics,
                bpm=bpm, duration=duration, language=lang, seed=actual_seed,
                model=MCFG["ace_config"], music_lm=MCFG["ace_lm"],
                steps=params.inference_steps, lm_cfg_scale=params.lm_cfg_scale))
            if records.timings(lrc):
                records.save_lrc(a["path"], lrc)
        return {"path": a["path"], "seed": actual_seed, "reference_lrc":ref_lrc}

    def generate(self, caption, lyrics, bpm, duration, lang, seed=None, reference_opts=None):
        """完整版。返回 {path, seed}。"""
        return self._generate(caption, lyrics, bpm, duration, lang, seed=seed, reference_opts=reference_opts,
                              lm_cfg_scale=GCFG.get("full_lm_cfg_scale"))

    def preview(self, caption, lyrics, bpm, lang, seed=None, reference_opts=None):
        """预览版：只唱副歌、约 30 秒、关闭语言模型 CFG。返回 {path, seed}。"""
        from .templates import chorus_excerpt
        return self._generate(caption, chorus_excerpt(lyrics), bpm, GCFG.get("preview_seconds", 30), lang,
                              seed=seed, reference_opts=reference_opts, lm_cfg_scale=GCFG.get("preview_lm_cfg_scale", 1.0),
                              save_dir=str(OUT_DIR / "preview"))

    def trim(self):
        """Give cached video memory back to the driver, so that a subprocess can use it."""
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()

    @contextlib.contextmanager
    def lm_parked(self):
        """临时把 5Hz 语言模型挪到内存，腾出约 7GB 显存给 Seed-VC / Demucs 子进程，用完挪回。
        实测：不腾显存时 Seed-VC 处理 60 秒人声要 65 秒（显存不足、退化到共享内存），腾出后约 11 秒。
        调用方需已持有 GPU_LOCK。只对 pt 后端生效。"""
        m = getattr(self.llm, "llm", None)
        parked = False
        if m is not None and getattr(self.llm, "llm_backend", "") == "pt" and str(self.llm.device).startswith("cuda"):
            t = time.time()
            m.to("cpu")
            torch.cuda.empty_cache()
            parked = True
            print(f"[engine] 语言模型暂存到内存 {time.time() - t:.1f}s", flush=True)
        try:
            yield
        finally:
            if parked:
                t = time.time()
                m.to(self.llm.device)
                print(f"[engine] 语言模型已挪回显卡 {time.time() - t:.1f}s", flush=True)

    def write_lyrics_builtin(self, query, lang):
        """Ollama 不可用时的兜底：ACE-Step 自带语言模型写词（不太遵循指令）。"""
        with GPU_LOCK:
            with jobs.interruptible(self.llm.llm):
                meta, _ = self.llm.create_sample_from_query(query, instrumental=False, vocal_language=lang)
        return meta
