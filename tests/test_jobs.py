import unittest
from songstudio import jobs


class TestJobs(unittest.TestCase):
    def test_busy_until_unwound(self):
        with jobs.start("生成"):
            jobs.cancel()
            with self.assertRaises(jobs.Busy):
                with jobs.start("覆盖"):
                    self.fail()
            with self.assertRaises(jobs.Cancelled):
                jobs.saving()
        with jobs.start("再次生成"):
            jobs.checkpoint()

    def test_commit(self):
        with jobs.start("保存"):
            jobs.saving()
            self.assertIn("等待", jobs.cancel())
            jobs.checkpoint()

    def test_failure_releases(self):
        with self.assertRaises(ValueError):
            with jobs.start("预览"):
                raise ValueError()
        self.assertIn("没有", jobs.cancel())

    def test_non_generation(self):
        with jobs.start("分轨", False):
            jobs.cancel()
            jobs.checkpoint()
