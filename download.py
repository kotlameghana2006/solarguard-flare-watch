"""Download Level-1 zips.  Usage: python download.py 2024-06-01 2024-06-30"""
import re, sys, time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import urlopen
import pandas as pd

BASE = "https://data.issdc.gov.in/al1/data"
listings = {}

def retry(job):
    """Try again after a dropped connection; a 404 is final."""
    for attempt in range(5):
        try:
            return job()
        except HTTPError:
            raise
        except OSError:
            if attempt == 4:
                raise
            print("connection problem, waiting...")
            time.sleep(15 * (attempt + 1))

def links(url):
    """All zip links in this folder and the folders inside it."""
    if url not in listings:
        html = retry(lambda: urlopen(url, timeout=60).read()).decode("utf-8", "ignore")
        found = []
        for h in re.findall(r'href="([^"]+)"', html):
            full = urljoin(url, h)
            if full.endswith(".zip"):
                found.append(full)
            elif full.startswith(url) and full != url and full.endswith("/"):
                found += links(full)
        listings[url] = found
    return listings[url]

def fetch(url, folder):
    out = Path(folder) / url.split("/")[-1]
    if out.exists() or out.with_suffix("").is_dir():
        return
    part = out.with_name(out.name + ".part")
    with urlopen(url, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(out)                      # only finished files get the .zip name
    print("saved", out.name)

start, end = sys.argv[1], sys.argv[2]
failed = []
for day in pd.date_range(start, end):
    y, m, d = f"{day:%Y}", f"{day:%m}", f"{day:%d}"
    for folder, url, tag in [
        ("data/solexs", f"{BASE}/solexs/level1/{y}/{m}/", f"_{y}{m}{d}_"),
        ("data/hel1os", f"{BASE}/hel1os/level1/{y}/{m}/{d}/", f"_{y}{m}{d}_"),
    ]:
        try:
            found = [u for u in links(url) if tag in u]
            if not found:
                failed.append(f"{folder} {day:%Y-%m-%d}: no files")
            for u in found:
                retry(lambda: fetch(u, folder))
                time.sleep(1)              # be gentle with the server
        except Exception as e:
            failed.append(f"{folder} {day:%Y-%m-%d}: {e}")
print("\n".join(failed) if failed else "All days downloaded.")