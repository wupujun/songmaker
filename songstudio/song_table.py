"""Keep checkbox selection independent from the current playback row."""
from html import escape


def render(files, rows):
    if not files:
        return '<div class="empty-songs">暂无歌曲 · 生成完整版后，作品会出现在这里</div>'
    headers = "".join(f'<th><button type="button" data-sort="{i}">{h}</button></th>'
                      for i, h in enumerate(("歌曲", "版本", "时长", "生成时间")))
    out = [f'<div class="song-scroll"><table><thead><tr>{headers}',
           '<th><label><input type="checkbox" aria-label="全选歌曲" class="all"> 选择</label></th>',
           '</tr></thead><tbody>']
    for path, cells in zip(files, rows):
        name = escape(path.name)
        out.append(f'<tr><td><button type="button" title="{name}">{escape(cells[0])}</button></td>')
        out.extend(f'<td>{escape(c)}</td>' for c in cells[1:])
        out.append(f'<td><input type="checkbox" value="{name}" aria-label="选择 {name}"></td></tr>')
    return "".join(out) + '</tbody></table></div>'


CSS = """
#lib .song-scroll {max-height:410px;overflow:auto;border-radius:12px}
#lib .song-scroll :is(table,thead,tbody,tr,th,td), #lib .song-scroll {border:none!important;box-shadow:none!important}
#lib .empty-songs {padding:44px 16px;text-align:center;background:#15161d;color:#aaaabc;border-radius:12px}
#lib table {width:100%;border-collapse:separate;border-spacing:0;font-size:14px}
#lib th {position:sticky;top:0;background:#191827;z-index:1;text-align:left}
#lib td,#lib th {padding:12px 16px!important;white-space:nowrap;text-align:left}
#lib th {color:#b3b3c5!important;background:#20212a!important}
#lib td {background:#15161d!important;color:#e7e7ef!important}
#lib tbody tr:nth-child(even) td {background:#191a22!important}
#lib tbody tr:has(input:checked) td {background:#332c55!important}
#lib tbody tr:hover td {background:#272838!important}
@media(max-width:650px){#lib td,#lib th {padding:10px 6px!important;font-size:12px}
#lib tr td:first-child {min-width:150px!important}
#lib td:nth-child(2),#lib th:nth-child(2) {display:none}}
#lib td:first-child {white-space:normal;min-width:150px;overflow-wrap:anywhere}
#lib tbody tr:nth-child(even) {background:#171725}
#lib tr:has(input:checked) td {background:#302451}
#lib th:last-child,#lib td:last-child {width:88px;text-align:center}
#lib input {width:17px;height:17px;accent-color:#9663ff;vertical-align:middle;cursor:pointer}
#lib button,#lib label {cursor:pointer;color:inherit;font:inherit;text-align:left;background:none;border:0}
#lib th button:hover,#lib td button:hover {color:#bd9dff}
#lib th[aria-sort=ascending] button:after {content:' ↑'}
#lib th[aria-sort=descending] button:after {content:' ↓'}
"""

JS = """
if (!element.dataset.boundSongs) {
  element.dataset.boundSongs='1';
  element.addEventListener('click', e=>{
    const cell=e.target.closest('td,th');
    if (!cell) return;
    const table=cell.closest('table');
    const body=table.tBodies[0];
    if (cell.cellIndex===4) {
      if (e.target===cell) cell.querySelector('input').click();
    } else if (cell.tagName==='TD') {
      trigger('submit',{song:cell.parentElement.querySelector('input').value});
    } else {
      const n=cell.cellIndex, asc=cell.getAttribute('aria-sort')!=='ascending';
      table.querySelectorAll('th').forEach(h=>h.removeAttribute('aria-sort'));
      cell.setAttribute('aria-sort',asc?'ascending':'descending');
      const cmp=new Intl.Collator('zh',{numeric:true});
      [...body.rows].sort((a,b)=>(asc?1:-1)*cmp.compare(a.cells[n].textContent,b.cells[n].textContent))
        .forEach(row=>body.append(row));
    }
  });
  element.addEventListener('change',e=>{
    if (!e.target.matches('input')) return;
    const boxes=[...element.querySelectorAll('tbody input')];
    const all=element.querySelector('.all');
    if (e.target===all) boxes.forEach(b=>b.checked=all.checked);
    const n=boxes.filter(b=>b.checked).length;
    all.checked=n>0 && n===boxes.length;
    all.indeterminate=n>0 && n<boxes.length;
    trigger('input',{count:n});
  });
}
"""

PICK = "() => [[...document.querySelectorAll('#lib tbody input:checked')].map(b=>b.value)]"
CONFIRM = "(names, state) => [[...document.querySelectorAll('#lib tbody input:checked')].map(b=>b.value), state]"
RESET = """() => {
 document.querySelectorAll('#lib input').forEach(b=>{b.checked=false;b.indeterminate=false});
 return [];
}"""

# Gradio's waveform players can own detached Audio objects. Observe native
# play events as well as play() so keyboard, autoplay and waveform clicks agree.
PLAYBACK = """<script>
(() => {
  if (window.__songPlayback) return;
  const channel = window.BroadcastChannel ? new BroadcastChannel('songstudio-playback') : null;
  let current = null;
  function stop() {
    const previous = current;
    current = null;
    if (previous && !previous.paused) previous.pause();
  }
  function claim(audio) {
    if (!(audio instanceof HTMLAudioElement) || audio.paused || current === audio) return;
    stop();
    current = audio;
    channel?.postMessage('pause');
  }
  if (channel) channel.onmessage = stop;
  document.addEventListener('play', e => claim(e.target), true);
  const original = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function(...args) {
    const result = original.apply(this,args);
    claim(this);
    return result;
  };
  window.addEventListener('pagehide', stop);
  window.__songPlayback = {stop};
})();
</script>"""
