"""Rewrite the example block in README.md with today's real command output.

The block between the two markers is replaced by the contents of
results/live/example_spx.txt, which the live workflow produces by running
``python -m rnd SPX --days 30`` on the day's delayed quotes. Nothing else in the
README is touched, and nothing is written if either the markers or the file are missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- live-example:start -->", "<!-- live-example:end -->"


def render(readme: str, output: str) -> str:
    a, b = readme.find(START), readme.find(END)
    if a < 0 or b < a or not output.strip():
        return readme
    block = f"{START}\n```text\n$ rnd SPX\n{output.rstrip()}\n```\n"
    return readme[:a] + block + readme[b:]


def main() -> int:
    readme_p, out_p = ROOT / "README.md", ROOT / "results" / "live" / "example_spx.txt"
    if not out_p.exists():
        print("no example output yet; README left as it is")
        return 0
    old = readme_p.read_text(encoding="utf-8")
    new = render(old, out_p.read_text(encoding="utf-8"))
    if new != old:
        readme_p.write_text(new, encoding="utf-8")
        print("README example refreshed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
