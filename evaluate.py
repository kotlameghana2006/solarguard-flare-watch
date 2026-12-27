"""Detection score per month and flare class.  Run after catalog.py."""
import pandas as pd

df = pd.read_parquet("data/combined.parquet")
goes = pd.read_csv("data/goes.csv", parse_dates=["start", "peak"])
found = pd.read_csv("data/soft_events.csv", parse_dates=["start", "peak", "end"])

has_soft = df.soft.reindex(goes.peak.dt.floor("min")).notna().values
goes = goes[has_soft & goes.goes_class.str[0].isin(list("CMX")).values].reset_index(drop=True)

used, hit = set(), []
for f in goes.itertuples():                      # one detection can match only one flare
    gap = (found.peak - f.peak).abs().drop(index=list(used))
    ok = len(gap) > 0 and gap.min() <= pd.Timedelta("5min")
    if ok:
        used.add(gap.idxmin())
    hit.append(ok)
goes["caught"] = hit

rows = []
for month, g in goes.groupby(goes.peak.dt.strftime("%Y-%m")):
    mine = found[found.peak.dt.strftime("%Y-%m") == month]
    row = {"month": month}
    for c in "CMX":
        k = g[g.goes_class.str[0] == c]
        row[c] = f"{k.caught.sum()}/{len(k)}"
    row["detections"] = len(mine)
    row["unmatched"] = len(set(mine.index) - used)
    rows.append(row)
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("data/detection_scores.csv", index=False)