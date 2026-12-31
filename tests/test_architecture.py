"""分层的规矩：谁可以引用谁。标准见 docs/acceptance.md，M1 等是那里的编号。"""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "songstudio"
# 还在直接运行 Seed-VC 环境里的程序，没有走 providers 的模块。只许减少，不许增加。
NOT_YET = {"edit", "phrasing", "resing", "voice_only"}


def imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield from (f"{node.module or ''}.{a.name}".strip(".") for a in node.names)


class Architecture(unittest.TestCase):
    def test_M1_workflows_know_nothing_of_the_page(self):
        for path in [*(CODE / "workflows").glob("*.py"), *(CODE / "providers").glob("*.py"), CODE / "cli.py"]:
            for name in imports(path):
                with self.subTest(path.name):
                    self.assertNotRegex(name, r"^(gradio|ui|songstudio\.ui)\b")

    def test_M2_only_the_engine_knows_ace_step(self):
        users = {p.stem for p in CODE.rglob("*.py") if any(re.match(r"(acestep|torch)\b", n) for n in imports(p))}
        self.assertEqual(users, {"engine"})
        leaks = {p.stem for p in CODE.rglob("*.py") if p.stem != "engine" and re.search(r"(?i)engine\.(dit|llm|_generate)\b", p.read_text(encoding="utf-8"))}
        self.assertEqual(leaks, set())

    def test_M3_seed_vc_is_run_in_known_places_only(self):
        users = {p.stem for p in CODE.glob("*.py") if re.search(r"SEEDVC_DIR\s*/\s*\"\.venv", p.read_text(encoding="utf-8"))}
        self.assertEqual(users, NOT_YET)

    def test_M4_every_standard_has_a_test(self):
        wanted = set(re.findall(r"^\| ([A-Z]\d+) \|", (ROOT / "docs/acceptance.md").read_text(encoding="utf-8"), re.M))
        found = {m for p in (ROOT / "tests").glob("test_*.py") for m in re.findall(r"def test_([A-Z]\d+)_", p.read_text(encoding="utf-8"))}
        self.assertEqual(wanted, found)


if __name__ == "__main__":
    unittest.main()
