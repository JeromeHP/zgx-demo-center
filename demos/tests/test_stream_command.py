"""zgx_demo_lib.stream_command: the pipe behind every install and launch console.

A progress bar that redraws one line with \\r for ~30 s went past asyncio's
64 KiB line limit, readline() raised, and the install SSE response died
mid-chunk. The launcher reported "Lost connection to install server" for an
install (Wildfire's basemap) that had actually finished.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import zgx_demo_lib  # noqa: E402
from zgx_demo_lib import CommandExit, stream_command  # noqa: E402

PY = sys.executable


def run(cmd: str) -> list:
    async def collect():
        return [x async for x in stream_command(cmd, ROOT)]
    return asyncio.run(collect())


def test_long_progress_bar_shows_its_final_frame_and_the_stream_survives():
    # ~165 KB of \r redraws before the first newline -- well past the old 64 KiB limit
    script = ("import sys\n"
              "for i in range(3000): sys.stdout.write('downloading %4d/3000 [' % i + '#' * 40 + ']\\r')\n"
              "print()\n"
              "print('done: basemap')\n")
    out = run(f'{PY} -c "{script}"')
    assert out[-1].code == 0 and isinstance(out[-1], CommandExit)
    lines = [x for x in out if not isinstance(x, CommandExit)]
    assert lines[0].startswith("downloading 2999/3000")          # the bar's final state, one line
    assert "\r" not in lines[0]
    assert lines[-1] == "done: basemap"


def test_line_over_the_limit_is_trimmed_not_fatal(monkeypatch):
    monkeypatch.setattr(zgx_demo_lib, "STREAM_LINE_LIMIT", 4096)
    out = run(f"{PY} -c \"print('x' * 20000); print('after')\"")
    lines = [x for x in out if not isinstance(x, CommandExit)]
    assert any("trimmed" in x for x in lines) and lines[-1] == "after"
    assert out[-1].code == 0


def test_plain_output_and_blank_lines_are_unchanged():
    out = run(f"{PY} -c \"print('a'); print(); print('b'); raise SystemExit(3)\"")
    assert out[:-1] == ["a", "", "b"] and out[-1].code == 3
