"""Download a small set of CC0 / public-domain photos from Wikimedia Commons.

The photos are only used to build the README figures and to sanity-check the
search example. They are not committed. Every file's licence is read from the
Commons API (extmetadata.LicenseShortName) and written to `credits.tsv` next
to the images; files whose licence is not CC0 or public domain are skipped.

Usage:
    python scripts/fetch_samples.py OUT_DIR
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "clip-multilingual-ort-sample-fetcher/0.1 (figure generation script)"

# (short name, Commons search terms). Two photos per topic.
TOPICS = [
    ("dog", "dog photograph"),
    ("cat", "cat photograph"),
    ("beach", "beach sea sand"),
    ("mountain", "snowy mountain landscape"),
    ("city_night", "city skyline night"),
    ("train", "train railway"),
    ("bicycle", "bicycle"),
    ("flower", "flower blossom macro"),
    ("food", "bowl of noodles food"),
    ("car", "red car"),
    ("forest", "forest trees path"),
    ("bird", "bird on branch"),
]
PER_TOPIC = 2
OK_LICENSES = ("cc0", "public domain", "pd")


def get(url: str, timeout: int = 60) -> bytes:
    """GET with a few retries; Commons answers 429 when requests come too fast."""
    for attempt in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def api(params: dict) -> dict:
    params = {**params, "format": "json"}
    return json.loads(get(API + "?" + urllib.parse.urlencode(params), timeout=30))


def search(terms: str, limit: int = 30) -> list[dict]:
    # haswbstatement:P275=Q6938433 -> structured data says "licence: CC0".
    data = api(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{terms} haswbstatement:P275=Q6938433 filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime",
            "iiurlwidth": 640,
        }
    )
    pages = data.get("query", {}).get("pages", {})
    return sorted(pages.values(), key=lambda p: p.get("index", 0))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    credits = ["file\ttopic\tsource\tauthor\tlicense"]
    for topic, terms in TOPICS:
        got = 0
        for page in search(terms):
            if got >= PER_TOPIC:
                break
            info = (page.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ("image/jpeg", "image/png"):
                continue
            meta = info.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            if not any(k in lic.lower() for k in OK_LICENSES):
                continue
            thumb = info.get("thumburl")
            if not thumb:
                continue
            name = f"{topic}_{got + 1}.jpg"
            (out / name).write_bytes(get(thumb))
            author = meta.get("Artist", {}).get("value", "").replace("\t", " ").replace("\n", " ")
            credits.append(
                f"{name}\t{topic}\t{info.get('descriptionurl', '')}\t{author}\t{lic}"
            )
            got += 1
            time.sleep(0.5)
        print(f"{topic}: {got}")
    (out / "credits.tsv").write_text("\n".join(credits) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
