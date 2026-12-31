"""Run one step for the studio: python run.py <script> <arguments>.

Expected failures become one last line starting with 错误：, which the studio shows to the user.
"""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    try:
        runpy.run_path(str(Path(__file__).with_name(sys.argv[0] + ".py")), run_name="__main__")
    except ValueError as exc:
        print("错误：" + str(exc).splitlines()[0], flush=True)
        sys.exit(3)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print("错误：" + exc.code, flush=True)
            sys.exit(3)
        raise
