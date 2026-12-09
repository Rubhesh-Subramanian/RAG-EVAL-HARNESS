"""Fetch full GOV.UK guidance pages into a corpus folder via the public Content API.

    python scripts/fetch_govuk.py data/govuk_corpus /holiday-entitlement-rights /statutory-sick-pay

GOV.UK content is published under the Open Government Licence v3.0.
"""

import html
import re
import sys
from pathlib import Path

import requests

API = "https://www.gov.uk/api/content"


def strip_html(s: str) -> str:
    s = re.sub(r"<(br|/p|/li|/h\d)>", "\n", s)
    return html.unescape(re.sub(r"<[^>]+>", " ", s))


def fetch(path: str) -> list[tuple[str, str, str]]:
    data = requests.get(API + path, timeout=30).json()
    details = data.get("details", {})
    pages = []
    if "parts" in details:  # multi-page guides
        for part in details["parts"]:
            pages.append((f"{path}/{part['slug']}", part["title"], strip_html(part["body"])))
    elif "body" in details:
        pages.append((path, data.get("title", path), strip_html(details["body"])))
    return pages


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[2:]:
        for source, title, body in fetch(path):
            name = source.strip("/").replace("/", "__") + ".md"
            (out / name).write_text(f"---\nsource: {source}\ntitle: {title}\n---\n{body}\n", encoding="utf-8")
            print("wrote", out / name)


if __name__ == "__main__":
    main()
