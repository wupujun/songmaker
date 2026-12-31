import threading
import time
import unittest
from types import SimpleNamespace

from songstudio.util import close_aside, with_ticker


class LeavingPage(unittest.TestCase):
    def test_closing_does_not_wait_for_the_work(self):
        go, ended = threading.Event(), []

        def page():
            try:
                yield from with_ticker(go.wait, "", 1, time.time(), every=.05)
            finally:
                ended.append(True)
        run = page()
        next(run)
        t = time.monotonic()
        holder = SimpleNamespace(iterator=run)
        del run
        th = close_aside(holder)
        del holder
        self.assertLess(time.monotonic() - t, .5)
        self.assertFalse(ended)  # still counted as running, so nothing else starts on top of it
        go.set()
        th.join(5)
        self.assertTrue(ended)

    def test_a_plain_generator_waits_elsewhere_too(self):
        go = threading.Event()

        def page():  # nothing to clean up here: only its destruction ends the ticker
            for x in with_ticker(go.wait, "", 1, time.time(), every=.05):
                yield x
        holder = SimpleNamespace(iterator=page())
        next(holder.iterator)
        t = time.monotonic()
        th = close_aside(holder)
        time.sleep(.1)
        del holder
        self.assertLess(time.monotonic() - t, .5)
        go.set()
        th.join(5)
        self.assertFalse(th.is_alive())

    def test_closing_while_the_next_line_is_made(self):
        run = with_ticker(lambda: time.sleep(.4), "", 1, time.time(), every=.2)
        next(run)
        reader = threading.Thread(target=lambda: next(run))
        reader.start()
        th = close_aside(SimpleNamespace(iterator=run))
        th.join(5)
        self.assertFalse(th.is_alive())
        reader.join()


if __name__ == "__main__":
    unittest.main()
