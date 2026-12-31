"""Library transport, lyric scroll and editing."""
from html import escape
from pathlib import Path
from urllib.parse import quote
from . import records


def render(path):
    if not path:
        return ""
    p = Path(path)
    data = records.read(p)
    rows = records.timings(records.lrc(p))
    src = "/gradio_api/file=" + quote(str(p.resolve()), safe="/") + f"?v={p.stat().st_mtime_ns}"
    out = [f'<audio style="width:100%" controls preload="metadata" src="{src}"></audio>']
    if rows:
        if any(a[0] == b[0] for a, b in zip(rows, rows[1:])):
            out.append('<small>部分歌词时间重叠，可展开「生成信息 · 同步歌词校准」修改时间。</small>')
        out.append('<div class="lines" aria-label="同步歌词">')
        for t, line in rows:
            out.append(f'<button type="button" data-at="{t}">{escape(line)}</button>')
        out.append('</div>')
    else:
        plain = data.get("lyrics") or "暂无歌词。可在下方粘贴带时间戳的 LRC 歌词。"
        out.append(f'<pre style="white-space:pre-wrap;max-height:180px;overflow:auto">{escape(str(plain))}</pre>')
    if data:
        summary = [str(data[k]) for k in ("title", "kind", "language") if data.get(k)]
        if data.get("bpm"):
            summary.append(f'{data["bpm"]} BPM')
        out.append('<small>' + escape(" · ".join(summary)) + '</small>')
    return "".join(out)


CSS = """
#song-player .lines {height:185px; overflow:auto; padding:72px 0; box-sizing:border-box;
 background:linear-gradient(140deg,#211837,#111322);border-radius:14px;margin:8px 0}
#song-player .lines button {display:block;width:100%;padding:8px;color:#b9b6cd;
 text-align:center;font-size:15px;line-height:1.45;cursor:pointer;background:transparent;border:0}
#song-player .lines button.active {color:#e0c4ff;font-size:19px;font-weight:bold}
#song-player .lines button:hover {color:white}
"""

JS = """
if (!element.dataset.lyricsBound) {
  element.dataset.lyricsBound='1';
  // Not the autoplay attribute: Gradio builds every new content a second time out of sight, and that copy would sound too.
  let heard='';
  const start = () => {
    const audio=element.querySelector('audio');
    if (!audio || audio.src===heard) return;
    heard=audio.src;
    audio.play().catch(()=>{});
  };
  new MutationObserver(start).observe(element,{childList:true,subtree:true,attributes:true,attributeFilter:['src']});
  const sync = e => {
    const audio=e.target;
    if (audio.tagName!=='AUDIO') return;
    const lines=element.querySelector('.lines');
    if (!lines) return;
    const prev=lines.querySelectorAll('.active');
    const next=Array.from(lines.children).reverse().find(b=>Number(b.dataset.at)<=audio.currentTime);
    if (next?.classList.contains('active')) return;
    prev.forEach(b=>b.classList.remove('active'));
    if (!next) { lines.scrollTop=0; return; }
    for (const b of lines.children) if (b.dataset.at===next.dataset.at) b.classList.add('active');
    lines.scrollBy({top:next.getBoundingClientRect().top-lines.getBoundingClientRect().top
       -(lines.clientHeight-next.offsetHeight)/2,behavior:'smooth'});
  };
  for (const event of ['timeupdate','seeked','loadedmetadata']) element.addEventListener(event,sync,true);
  element.addEventListener('click',e=>{
    const b=e.target.closest('button[data-at]');
    const a=element.querySelector('audio');
    if (a && b) { a.currentTime=Number(b.dataset.at); a.play().catch(()=>{}); }
  });
}
"""
