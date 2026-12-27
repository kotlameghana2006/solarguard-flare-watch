"""Do hard X-rays peak before soft X-rays?  Run after catalog.py."""
import pandas as pd
from catalog import detect, detect_hard

df = pd.read_parquet("data/combined.parquet")
soft, hard = detect(df.soft), detect_hard(df.hard)

rows = []
for f in soft.itertuples():
    near = hard[(hard.peak >= f.start - pd.Timedelta("5min")) &
                (hard.peak <= f.peak + pd.Timedelta("5min"))]
    if len(near):
        h = near.loc[near.excess.idxmax()]        # strongest hard burst of this flare
        rows.append({"soft_peak": f.peak, "hard_peak": h.peak,
                     "lead_min": (f.peak - h.peak).total_seconds() / 60})

r = pd.DataFrame(rows, columns=["soft_peak", "hard_peak", "lead_min"])
r.to_csv("data/hard_lead.csv", index=False)
print(f"{len(r)} of {len(soft)} soft X-ray flares also had a hard X-ray burst")
if len(r):
    q = r.lead_min.quantile([.25, .5, .75])
    print(f"hard peak came first in {(r.lead_min > 0).mean():.0%} of them")
    print(f"median lead {q[.5]:.0f} min (middle half: {q[.25]:.0f} to {q[.75]:.0f} min)")