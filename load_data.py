"""Step 1: PRADAN files -> data/combined.parquet (1-minute, soft + hard)."""
import gzip, io, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits

def members(folder, match):
    """Yield (name, bytes) for matching files, including files inside zips."""
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if match(n):
                        yield n, z.read(n)
        elif p.is_file() and match(str(p)):
            yield str(p), p.read_bytes()

def open_fits(name, raw):
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return fits.open(io.BytesIO(raw))

def col(data, key):
    return np.asarray(data[key]).astype(float)

def read_solexs(name, raw):
    with open_fits(name, raw) as h:
        d = h[1].data
        t = pd.to_datetime(col(d, "TIME"), unit="s")   # Unix seconds
        return pd.Series(col(d, "COUNTS"), index=t)

def read_hel1os(name, raw):
    with open_fits(name, raw) as h:
        parts = []
        for i in (2, 3, 4):                  # 20-30, 30-40, 40-60 keV
            d = h[i].data
            t = pd.to_datetime((col(d, "MJD") - 40587) * 86400, unit="s")
            band = pd.Series(col(d, "CTR"), index=t).replace([np.inf, -np.inf], np.nan)
            parts.append(band.resample("1min").mean())   # align bands by minute
    return pd.concat(parts, axis=1, sort=True).sum(axis=1, min_count=3)

SOURCES = {
    "soft": ("data/solexs", lambda n: "SDD2" in n and ".lc" in n, read_solexs),
    "hard": ("data/hel1os", lambda n: n.endswith("lightcurve_cdte1.fits"), read_hel1os),
}

def load(key):
    folder, match, reader = SOURCES[key]
    parts = [reader(n, raw) for n, raw in members(folder, match)]
    if not parts:
        sys.exit(f"No {key} light curves found under {folder}")
    s = pd.concat(parts).replace([np.inf, -np.inf], np.nan)
    s = s[~s.index.duplicated()].sort_index()
    return s.resample("1min").mean().rename(key)      # gaps stay NaN

if __name__ == "__main__":
    if "--inspect" in sys.argv:
        for key, (folder, match, _) in SOURCES.items():
            for name, raw in members(folder, match):
                print(f"\n{key}: {name}")
                with open_fits(name, raw) as h:
                    for i, x in enumerate(h):
                        print(i, x.name, getattr(x, "columns", None) and x.columns.names)
                break
    else:
        df = pd.concat([load("soft"), load("hard")], axis=1).sort_index()
        df = df.asfreq("1min")
        df.to_parquet("data/combined.parquet")
        print(df.notna().mean().rename("fraction of minutes with data"))