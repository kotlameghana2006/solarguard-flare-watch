"""Live soft X-ray feed from NOAA GOES (not Aditya-L1)."""
import json
from urllib.request import urlopen
import pandas as pd

URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-6-hour.json"

def goes_live():
    with urlopen(URL, timeout=30) as r:
        d = pd.DataFrame(json.load(r))
    d = d[d.energy == "0.1-0.8nm"]
    s = pd.Series(d.flux.values, index=pd.to_datetime(d.time_tag, utc=True))
    return s[s > 0].sort_index()

def flux_class(f):
    for letter, base in [("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7)]:
        if f >= base:
            return f"{letter}{f / base:.1f}"
    return "A"

def stale(s, minutes=15):
    return pd.Timestamp.now(tz="UTC") - s.index[-1] > pd.Timedelta(minutes=minutes)