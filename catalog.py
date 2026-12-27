"""Step 2: real GOES flare labels + our own soft/hard detections (master catalogue)."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sunpy.net import attrs as a, hek

def search_day(day):
    """One day of GOES flares, saved to disk so a rerun does not ask again."""
    cache = Path("data/goes_cache") / f"{day:%Y%m%d}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    for attempt in range(5):
        try:
            res = hek.HEKClient().search(a.Time(day, day + pd.Timedelta("1D")),
                                         a.hek.EventType("FL"),
                                         a.hek.OBS.Observatory == "GOES")
            break
        except OSError:
            if attempt == 4:
                raise
            print(f"{day:%d %b %Y}: connection problem, retrying...")
            time.sleep(10 * (attempt + 1))
    rows = [{k: str(r[v]) for k, v in [("start", "event_starttime"),
             ("peak", "event_peaktime"), ("goes_class", "fl_goescls")]} for r in res]
    out = pd.DataFrame(rows, columns=["start", "peak", "goes_class"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    return out

def saved_flares(times):
    """Use data/goes.csv from an earlier run if it already covers these days."""
    path = Path("data/goes.csv")
    if not path.exists():
        return None
    g = pd.read_csv(path, parse_dates=["start", "peak"])
    if set(times.normalize()) <= set(g.peak.dt.normalize()):
        print("using the saved flare list, data/goes.csv")
        return g
    return None

def noaa_report(times):
    """NOAA's yearly GOES flare report CSV, downloaded by hand into data/."""
    files = sorted(Path("data").glob("*flrpt*.csv"))
    if not files:
        return None
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    r.columns = r.columns.str.strip().str.lower()

    def utc(col):
        return pd.to_datetime(r[col], utc=True, errors="coerce").dt.tz_localize(None)

    g = pd.DataFrame({"start": utc("start_time"), "peak": utc("time"),
                      "goes_class": r.flare_class.astype(str).str.strip()}).dropna()
    g = g[g.goes_class.str.match(r"^[ABCMX]\d")]
    missing = {d.year for d in times} - set(g.peak.dt.year)
    if missing:
        raise SystemExit(f"Download the NOAA flare report CSV for: {sorted(missing)}")
    g = g[g.peak.dt.normalize().isin(times.normalize().unique())]
    print(f"using the NOAA flare report: {len(g)} flares on your SoLEXS days")
    return g.drop_duplicates("peak").sort_values("peak")

def goes_flares(times):
    """GOES flares for the days in `times`."""
    g = pd.concat([search_day(d) for d in times.normalize().unique()], ignore_index=True)
    g = g[g.goes_class.astype(str).str.match(r"^[ABCMX]\d")].copy()
    g["start"] = pd.to_datetime(g.start)
    g["peak"] = pd.to_datetime(g.peak)
    return g.drop_duplicates("peak").sort_values("peak")

def detect(s, ratio=1.15, min_rise=100.0, look=20, drop=0.15):
    """Causal detector: a sharp rise above the lowest level of the last `look` minutes."""
    low = s.rolling(look, min_periods=5).min()
    out, on, count, prev = [], False, 0, np.nan
    for t, x, b in zip(s.index, s.values, low.values):
        if not on:
            rising = x > b * ratio and x - b > min_rise and x > prev * 0.995
            count = count + 1 if rising else 0
            if count >= 2:                            # 2 minutes in a row
                on, count, bg, start, top, peak = True, 0, b, t, x, t
        else:
            if x > top:
                top, peak = x, t
            if np.isnan(x) or x < top - drop * (top - bg):   # fallen from the peak, or gap
                out.append({"start": start, "peak": peak, "end": t, "excess": top - bg})
                on = False
        prev = x
    if on:
        out.append({"start": start, "peak": peak, "end": s.index[-1], "excess": top - bg})
    return pd.DataFrame(out, columns=["start", "peak", "end", "excess"])

def detect_hard(s):
    return detect(s, ratio=2.0, min_rise=1.0, drop=0.25)   # HEL1OS counts are far smaller

def goes_flux(c):
    return {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[c[0]] * float(c[1:])

def class_name(excess, fit):
    """Estimated GOES class from SoLEXS counts above background."""
    flux = 10 ** (fit[0] * np.log10(max(excess, 1)) + fit[1])
    for letter, base in [("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7)]:
        if flux >= base:
            return f"{letter}{flux / base:.1f}"
    return "A"

def fit_classes(events, goes, cutoff):
    """Fit counts -> GOES flux using only flares before the cutoff (training data)."""
    pairs = []
    for f in goes[goes.peak < cutoff].itertuples():
        gap = (events.peak - f.peak).abs()
        if len(gap) and gap.min() <= pd.Timedelta("5min"):
            pairs.append((np.log10(max(events.excess[gap.idxmin()], 1)),
                          np.log10(goes_flux(f.goes_class))))
    x, y = np.array(pairs).reshape(-1, 2).T
    if len(x) < 5 or np.ptp(x) == 0:
        return None
    fit = np.polyfit(x, y, 1)
    if fit[0] <= 0:                 # brighter must mean stronger, else do not trust it
        return None
    err = np.median(np.abs(np.polyval(fit, x) - y))
    print(f"class fit: {len(x)} flares, typical error factor {10 ** err:.1f} (training data)")
    return fit.tolist()

def master(soft, hard, tol="5min"):
    """One row per soft flare; hard-only detections are added as their own rows."""
    tol, rows, used = pd.Timedelta(tol), [], set()
    for f in soft.to_dict("records"):
        near = hard[(hard.start <= f["end"] + tol) & (hard.end >= f["start"] - tol)]
        used.update(near.index)
        rows.append({**f, "channels": "hard+soft" if len(near) else "soft"})
    rows += [{**f, "channels": "hard"} for i, f in hard.iterrows() if i not in used]
    out = pd.DataFrame(rows).drop(columns="excess", errors="ignore")
    return out.sort_values("start") if len(out) else out

if __name__ == "__main__":
    df = pd.read_parquet("data/combined.parquet")
    days = df.index[df.soft.notna()]                # only days with SoLEXS
    goes = noaa_report(days)
    if goes is None:
        goes = saved_flares(days)
    if goes is None:
        goes = goes_flares(days)
    goes.to_csv("data/goes.csv", index=False)
    s, h = detect(df.soft), detect_hard(df.hard)
    fit = fit_classes(s, goes, df.index[int(len(df) * 0.6)])
    with open("data/class_fit.json", "w") as f:
        json.dump(fit, f)
    s["est_class"] = [class_name(e, fit) if fit else None for e in s.excess]
    s.to_csv("data/soft_events.csv", index=False)
    m = master(s, h)
    m.to_csv("data/master_catalog.csv", index=False)
    print(f"soft={len(s)} hard={len(h)} master={len(m)}")