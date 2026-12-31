import contextlib
import unittest
from unittest.mock import patch
try:
    import gradio
except ImportError:
    gradio=None
from songstudio import deepseek as _online
from pathlib import Path as _Path
_online.FOLDER = _Path(__file__).with_name("no-settings")  # tests never use the key or the choice of the user


@unittest.skipUnless(gradio,"use studio venv")
class Modes(unittest.TestCase):
    def test_flow(self):
        from songstudio import ui
        lyrics="今日的风，\n  你听见了吗？"
        prep=("pop",lyrics,88,"test","zh","",True)
        with patch.object(ui,"_prepare",return_value=iter([prep])) as write,patch.object(ui,"do_preview",return_value=[(0,)*6+(47,"sample","ok")]),patch.object(ui,"do_full",return_value=[(0,)*6+(47,"song",None,"done")]) as full:
            draft=list(ui.automatic("风","中文",180,None,True,"strings",112))[-1][0]
            list(ui.automatic("风","中文",180,draft,False,"strings",112))
            self.assertEqual(write.call_count,1)
            self.assertEqual(full.call_args.args[2:5],("strings",lyrics,112))
            self.assertEqual(full.call_args.args[9],47)
        with patch.object(ui,"_write_lyrics",side_effect=AssertionError):
            self.assertEqual(next(ui._prepare("","中文","piano",lyrics,88,180,None,"test","",0))[1],lyrics)
            with self.assertRaises(gradio.Error):
                next(ui._prepare("","中文","piano","",88,180,None,"test","",0))
        self.assertEqual(ui.use_reference("piano",112)[1:5],("piano",112,None,None))

    def test_chosen_voice_reaches_the_full_song(self):
        from songstudio import ui
        prep=("pop","词",88,"test","zh","",True)
        for singer,shown in (("abc","mine"),(None,"song")):
            with patch.object(ui,"_prepare",return_value=iter([prep])),patch.object(ui,"do_full",return_value=[(0,)*6+(47,"song","mine","done")]) as full:
                rows=list(ui.automatic("风","中文",60,None,False,singer=singer))
            self.assertEqual((full.call_args.args[10],full.call_args.kwargs["profile"]),(bool(singer),singer))
            self.assertEqual(rows[-1][3]["value"],shown)
            self.assertIn("所选人声" if singer else "AI 原唱",rows[-1][3]["label"])

    def test_preview_is_sung_by_the_chosen_voice(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from songstudio import ui
        prep=("pop","foreign words",88,"test","zh","",True)
        with tempfile.TemporaryDirectory() as d:
            ai=Path(d)/"ai.mp3"
            ai.write_bytes(b"engine")
            def clone(song,out,shift,ref,ok=True):
                self.assertEqual((str(song),ref),(str(ai),"ref.wav"))
                if ok: Path(out).write_bytes(b"chosen")
                return SimpleNamespace(returncode=0 if ok else 1,stdout="",stderr="坏了")
            def run(singer,ok=True):
                with patch.object(ui,"_prepare",side_effect=lambda *a,**k:iter([prep])),patch.object(ui,"ENGINE") as engine,\
                     patch.object(ui,"_lock",contextlib.nullcontext),patch.object(ui.voice,"select",return_value=("abc","小王","ref.wav")),\
                     patch.object(ui.voice,"clone",side_effect=lambda *a:clone(*a,ok=ok)) as change:
                    engine.preview.return_value=dict(path=str(ai),seed=47)
                    engine.lm_parked=contextlib.nullcontext
                    rows=list(ui.automatic("风","中文",60,None,True,singer=singer))
                    return [r[2] for r in rows if isinstance(r[2],(str,Path))],change.call_count,rows[-1][0]
            heard,changed,draft=run("abc")
            self.assertEqual(([Path(x).read_bytes() for x in heard],changed,draft["seed"]),([b"chosen"],1,47))
            self.assertEqual(ui.records.read(heard[0])["voice_name"],"小王")
            heard,changed,_=run("")
            self.assertEqual((heard,changed),([str(ai)],0))
            with self.assertRaisesRegex(gradio.Error,"人声失败"):  # never the other voice instead
                run("abc",ok=False)

    def test_chinese_words_are_sung_from_the_score(self):
        import tempfile
        from pathlib import Path
        from songstudio import ui
        prep=("pop with a male vocal","[Chorus]\n春风吹过山冈",88,"test","zh","",True)
        with tempfile.TemporaryDirectory() as d:
            mix=Path(d)/"mix.mp3"
            mix.write_bytes(b"sung")
            def sing(make,words,*a,**k):
                return dict(mix=mix,made=make(1),note="",lost=[])
            with patch.object(ui,"_prepare",side_effect=lambda *a,**k:iter([prep])),patch.object(ui,"ENGINE") as engine,\
                 patch.object(ui,"_lock",contextlib.nullcontext),patch.object(ui.voice,"select",return_value=("abc","小王","ref.wav")),\
                 patch.object(ui.voice_style,"read",return_value=dict(gender="female",range=[60,64,69])),\
                 patch.object(ui.direct,"sing",side_effect=sing) as sung,patch.object(ui.voice,"clone") as change:
                engine.preview.return_value=dict(path=str(Path(d)/"ai.mp3"),seed=47)
                rows=list(ui.automatic("风","中文",60,None,True,singer="abc"))
            self.assertEqual((sung.call_count,change.call_count,engine._generate.call_count),(1,0,0))
            self.assertEqual([r[2] for r in rows if isinstance(r[2],(str,Path))],[str(mix)])
            self.assertTrue(engine.preview.call_args[0][0].startswith("Solo female lead vocal"))
            self.assertEqual(ui.records.read(mix)["sung"],"score")

    def test_busy_writer_is_waited_for_and_spelled_words_are_refused(self):
        from songstudio import ui
        late=dict(up=False,model=None,message="llama-server 没有运行：The operation has timed out.")
        ready=dict(up=True,model="m",message="")
        with patch.object(ui,"_lock",contextlib.nullcontext),patch.object(ui.ollama,"status",side_effect=[late,ready]),patch.object(ui.lyricist,"write",return_value=dict(lyrics="词",mode="",model="m")):
            self.assertEqual(list(ui._write_lyrics("风","中文",60,0))[-1]["lyrics"],"词")
        off=dict(up=False,model=None,message="没有运行")
        with patch.object(ui,"_lock",contextlib.nullcontext),patch.object(ui.ollama,"status",return_value=off),patch.object(ui,"ENGINE") as engine:
            engine.write_lyrics_builtin.return_value=dict(lyrics="[zh] shi4 bu2 shi4 gan3 jue2 you3 dian3")
            with self.assertRaisesRegex(gradio.Error,"拼音"):
                list(ui._write_lyrics("风","中文",60,0))
