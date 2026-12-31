import unittest
from songstudio import rewrite as r

class RewriteTests(unittest.TestCase):
    def test_keep_layout(self):
        text="[Verse 1]\n海风，等我！\n\n[Chorus]\n海风  等我！"
        result=r.rewrite(text,ask=lambda *a,**kw:'{"0":"山雨","1":"归来"}')
        self.assertEqual(result,"[Verse 1]\n山雨，归来！\n\n[Chorus]\n山雨  归来！")

    def test_retry_only_invalid(self):
        calls=iter(['{"0":"雨","1":"归来"}','{"0":["雨","新月"],"1":"忽略"}'])
        self.assertEqual(r.rewrite("海风 等我",ask=lambda *a,**k:next(calls)),"新月 归来")

    def test_same_layout(self):
        self.assertTrue(r.same_layout("海风，等我！\n[Chorus] 海风 等我", "山雨，归来！\n[Chorus] 山雨 归来"))
        self.assertFalse(r.same_layout("海风，等我！", "山雨，归来。"))
        self.assertFalse(r.same_layout("海风", "山雨 归来"))
        self.assertFalse(r.same_layout("海风", ""))
        self.assertFalse(r.same_layout("[Verse]\n海风", "[Chorus]\n海风"))

    def test_reject_original_copy(self):
        calls = iter(['{"0":"海风"}', '{"0":"山雨"}'])
        self.assertEqual(r.rewrite("海风", ask=lambda *a, **k: next(calls)), "山雨")

    def test_fail_closed(self):
        for text in ("","[Intro]","等我","海风"*30):
            with self.assertRaises(ValueError):
                r.rewrite(text,ask=lambda *a,**k:'{"0":"等我"}')

    def test_constrained_retry(self):
        from unittest.mock import patch
        with patch.object(r.ollama,"list_models",return_value=[r.MODEL]),patch.object(r.ollama,"chat",return_value='{"0":"雨"}'),patch.object(r.ollama,"call",return_value={"choices":[{"message":{"content":"细雨"}}]}) as call:
            self.assertEqual(r.rewrite("海风"),"细雨")
            self.assertIn("han han",call.call_args.args[1]["grammar"])
