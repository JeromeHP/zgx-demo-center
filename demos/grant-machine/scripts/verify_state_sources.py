"""Check every page in data/state_funding/sources.yaml the way the agent will see it.

The agent's `fetch_url` goes through app/egress.py: httpx, its default client
identity, no redirect following, the same Accept header, then the same HTML-to-
Markdown conversion. A page that answers a browser but not that request -- a 301 to
a trailing slash, a 403 to automated clients, a JavaScript bot challenge, an
ASP.NET page whose text sits inside a <form> -- is a page the agent cannot read or
cite. So this script makes exactly that request rather than a friendlier one.

  fetchable entries     must return 200 with readable text, or the script fails.
  fetchable: false      are reported but never fail it: they are listed so the agent
                        can name them for a person to check, not so it can read them.

On a clean run the file's top-level `verified:` date is updated in place (a regex
on that one line, so the file's comments survive).

Usage:
    python scripts/verify_state_sources.py
    python scripts/verify_state_sources.py --state "North Dakota"
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import date
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.discovery.state_sources import StateDirectory  # noqa: E402
from app.discovery.web import html_to_markdown  # noqa: E402

SOURCES = REPO_ROOT / "data" / "state_funding" / "sources.yaml"
MIN_TEXT_CHARS = 400   # less than this after conversion is chrome, not a page


def check(client: httpx.Client, url: str) -> tuple[bool, str]:
    # One retry on a dropped connection, and only on that: it is what the agent is told
    # to do ("try once more"), and tn.gov resets connections under repeated requests.
    # A 403 is never retried -- the agent is told not to, either.
    for attempt in (1, 2):
        try:
            resp = client.get(url, headers={"Accept": "text/html,text/plain,*/*"})
            break
        except httpx.HTTPError as exc:
            if attempt == 2:
                return False, f"{type(exc).__name__}: {exc} (after one retry)"
            time.sleep(3)
    if resp.status_code != 200:
        where = resp.headers.get("location")
        return False, f"HTTP {resp.status_code}" + (f" -> {where}" if where else "")
    if "html" not in (resp.headers.get("content-type") or "").lower():
        text = (resp.text or "").strip()
        title = ""
    else:
        title, text = html_to_markdown(resp.text or "")
    if len(text) < MIN_TEXT_CHARS:
        return False, f"only {len(text)} chars of text after conversion"
    return True, f"200, {len(text):,} chars, {title[:60]!r}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", help="check one state only")
    args = parser.parse_args()

    directory = StateDirectory.load(SOURCES)
    sources = directory.lookup(args.state) if args.state else directory.all_sources()
    if not sources:
        print(f"no sources found{f' for {args.state!r}' if args.state else ''}", file=sys.stderr)
        return 1

    failures = 0
    with httpx.Client(timeout=30.0, follow_redirects=False) as client:
        for src in sources:
            ok, detail = check(client, src.url)
            if src.fetchable:
                failures += 0 if ok else 1
                mark = "ok  " if ok else "FAIL"
            else:
                mark = "open" if ok else "skip"   # 'open' = no longer blocked: consider fetchable: true
            print(f"[{mark}] {src.state:<14} {src.funder[:48]:<48} {detail}")
            time.sleep(0.5)   # several entries share a host; do not hammer it

    if failures:
        print(f"\n{failures} fetchable source(s) failed. Fix or replace them; "
              "do not mark them fetchable: false just to pass.", file=sys.stderr)
        return 1

    if not args.state:
        text = SOURCES.read_text(encoding="utf-8")
        updated = re.sub(r'(?m)^verified: ".*"$', f'verified: "{date.today().isoformat()}"', text, count=1)
        SOURCES.write_text(updated, encoding="utf-8")
        print(f"\nAll fetchable sources passed; verified date set to {date.today().isoformat()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
