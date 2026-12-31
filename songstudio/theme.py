"""深色工作站风格主题与 CSS。"""
import gradio as gr

THEME = gr.themes.Soft(primary_hue="violet", secondary_hue="indigo", neutral_hue="zinc", radius_size="md").set(
    body_background_fill_dark="#0a0a12", background_fill_primary_dark="#0a0a12",
    background_fill_secondary_dark="#12121e", block_background_fill_dark="#14141f",
    block_border_color_dark="#25253a", border_color_primary_dark="#25253a",
    input_background_fill_dark="#1b1b2a", block_label_background_fill_dark="#1f1f33",
    button_secondary_background_fill_dark="#1f1f30", button_secondary_background_fill_hover_dark="#2a2a42",
    checkbox_label_background_fill_dark="#1b1b2a", table_even_background_fill_dark="#14141f",
    table_odd_background_fill_dark="#181826", body_text_color_dark="#e6e6f0",
    body_text_color_subdued_dark="#9a9ab5")

# 页面一打开就强制深色（Gradio 用 ?__theme=dark 切换）
DARK_HEAD = """<script>(function(){var u=new URL(location.href);
if(u.searchParams.get('__theme')!=='dark'){u.searchParams.set('__theme','dark');location.replace(u.href);}})();</script>"""

CSS = """:root,body.dark {color-scheme:dark}
body.dark,body.dark gradio-app {background:#0e0f14!important}
.gradio-container,.gradio-container .main,.gradio-container .contain {width:100%!important;min-width:0!important}
.gradio-container {max-width:1140px!important;margin:auto!important;padding:20px clamp(12px,3vw,36px)!important}
#hero {display:flex;align-items:center;justify-content:space-between;padding:20px 26px;border-radius:18px;
 background:linear-gradient(110deg,#201f36,#272344 60%,#1d2030)}
#hero h1 {margin:5px 0 0;color:#fafaff;letter-spacing:.03em;font-size:27px;font-weight:650}
#hero small {color:#bbb0ff;font-size:11px;font-weight:700;letter-spacing:.19em}
.wave {display:flex;align-items:center;gap:4px;height:56px;width:32%;justify-content:flex-end}
.wave i {width:5px;border-radius:5px;background:linear-gradient(#bca8ff,#8271ff)}
#sysbar {align-items:center;font-size:13px;color:#abacc1}
#sysbar button {flex:0 0 170px!important}
.gradio-container .tab-nav {gap:12px!important;border-color:#282933!important}
.gradio-container .tab-nav button {padding:12px 18px!important;font-weight:600!important}
.gradio-container button.lg,.gradio-container button.sm {border-radius:10px!important;box-shadow:none!important}
.gradio-container button.primary,#gen-btn {background:#7652e7!important;color:white!important;border:none!important}
#gen-btn,#prev-btn {min-height:48px}
#revision {background:#201d35!important;padding:15px!important;border-radius:12px}
#actions {display:grid!important;grid-template-columns:1fr 1.5fr 1.3fr 1fr 1fr;gap:10px}
#actions button {width:100%!important;min-width:0!important;min-height:42px}
#actions button:nth-child(4) {color:#ffa7af!important;background:#36212b!important}
#lib tbody tr {cursor:pointer}
.card {border-radius:14px!important;padding:10px!important}
#deepseek-key input, input[data-testid=textbox] {background:var(--input-background-fill)!important}
#writer-card .prose {padding:4px 12px}
#writer-card,#writer-card .styler {background:var(--block-background-fill)!important}
.hint,#status {color:#a7a7bf;font-size:14px}
#tpl label {border-radius:9px!important;padding:9px 12px!important}
.track {padding:8px 12px;border-radius:12px;background:#191923}
.track-name {font-weight:600}
footer {display:none!important}
#song-lyrics textarea,#song-style textarea,#quick textarea {
 overflow-y:scroll!important;scrollbar-gutter:stable;scrollbar-width:auto;
 scrollbar-color:#9084ce #242536;overscroll-behavior:contain;resize:vertical!important}
#song-lyrics textarea {height:clamp(210px,35vh,380px)!important;max-height:60vh!important}
#cancel-gen {color:#ffc2c9!important;background:#38212b!important;min-height:48px}
@media(max-width:700px){
 #actions {grid-template-columns:1fr 1fr}
 #hero {padding:15px} #hero h1 {font-size:21px}
 .wave {gap:2px;height:38px}
 .gradio-container .tab-nav {gap:0!important}
 .gradio-container .tab-nav button {padding:10px 6px!important;font-size:13px!important}
}
"""
