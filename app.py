"""SolarGuard: Aditya-L1 flare watch (replay).  Run: streamlit run app.py"""
import json
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catalog import class_name
from live import goes_live, flux_class, stale

IST = pd.Timedelta("5h30min")
st.set_page_config(page_title="Aditya-L1 Flare Watch", page_icon="☀️", layout="wide")

@st.cache_resource
def load():
    df = pd.read_parquet("data/combined.parquet")
    model = joblib.load("data/model.joblib")
    soft = pd.read_csv("data/soft_events.csv", parse_dates=["start", "peak", "end"])
    cat = pd.read_csv("data/master_catalog.csv", parse_dates=["start", "peak", "end"])
    with open("data/class_fit.json") as f:
        fit = json.load(f)
    goes = pd.read_csv("data/goes.csv", parse_dates=["start", "peak"])
    return df, model, soft, cat, fit, pd.read_csv("data/ablation.csv", index_col=0), goes

def sun_elevation(t, lat=22.0, lon=79.0):
    """Approximate solar elevation over central India, t in UTC."""
    dec = np.radians(-23.44) * np.cos(2 * np.pi * (t.dayofyear + 10) / 365)
    hour = np.radians((t.hour + t.minute / 60 + lon / 15 - 12) * 15)
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(dec) +
                                np.cos(la) * np.cos(dec) * np.cos(hour)))

df, model, soft_ev, catalog, fit, ablation, goes = load()
best, chances = model["soft_hard"], model["chances"]
times = best["prob"].index
COLORS = {"LOW": "#1f9d55", "MODERATE": "#d99a00", "ELEVATED": "#ef6c00",
          "HIGH": "#d32f2f", "NO DATA": "#6b7280"}

st.markdown("""<style>
[data-testid="stSidebar"] {background:#0b1a3a}
[data-testid="stSidebar"] * {color:#fff}
.block-container {padding-top:4rem}
.hero {background:linear-gradient(90deg,#0b1a3a,#1d3b78);color:#fff;border-radius:14px;padding:16px 22px}
.card {background:#fff;color:#111827;border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px;
       min-height:112px;box-shadow:0 2px 8px #0000000d;margin-bottom:8px}
.card small {color:#6b7280}.card b {font-size:1.6rem;display:block}
.stApp {background:#f4f6fb;color:#111827}
.stApp h3, .stApp h4, .stApp h5 {color:#0b1a3a}
.card {border-top:4px solid #1d3b78;transition:transform .15s, box-shadow .15s}
.card:hover {transform:translateY(-3px);box-shadow:0 8px 20px #0b1a3a22}
.stButton button {border-radius:10px;background:#1d3b78;border:0;width:100%}
.stButton button, .stButton button * {color:#fff !important}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:8px 10px;border-radius:8px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1d3b78}
</style>""", unsafe_allow_html=True)

def card(col, title, value, note="", color="#1f5fd0"):
    col.markdown(f'<div class="card"><small>{title}</small><b style="color:{color}">{value}</b>'
                 f'<small>{note}</small></div>', unsafe_allow_html=True)

# Alerts issued over the test period, each checked against the GOES flare list
in_flare = pd.Series(False, index=times)
for e in soft_ev.itertuples():
    in_flare[e.start:e.end] = True
on = ((best["prob"] >= best["thr"]).astype(int).rolling(10, min_periods=1).max() == 1) & ~in_flare
big = goes[goes.goes_class.str[0].isin(list("CMX"))]
alerts = []
for _, seg in on[on].groupby((on != on.shift()).cumsum()[on]):
    for n in range(0, len(seg), 30):             # a long alert is re-checked every 30 min
        part = seg.index[n:n + 30]
        t0, t1 = part[0], part[-1] + pd.Timedelta("30min")
        alerts.append({"issued": t0, "checked": t1,
                       "right": bool(((big.start > t0) & (big.start <= t1)).any())})

st.sidebar.title("☀️ SolarGuard")
page = st.sidebar.radio("Menu", ["Dashboard", "Live (GOES)", "Alerts", "Flare catalogue", "Reliability"])
st.sidebar.caption("Replay of past Aditya-L1 data. Research prototype, not an official warning.")

@st.fragment(run_every=60)
def live_panel():
    try:
        s = goes_live()
    except (OSError, ValueError):
        st.error("Could not reach the NOAA feed. Check the internet connection.")
        return
    flux, last = s.iloc[-1], s.index[-1].tz_convert("Asia/Kolkata")
    if stale(s):
        st.warning(f"The feed is out of date (last reading {last:%d %b %H:%M} IST).")
    elif flux >= 1e-5:
        st.error(f"FLARE NOW: {flux_class(flux)}")
    elif flux >= 1e-6:
        st.warning(f"Elevated: {flux_class(flux)} level")
    else:
        st.success(f"Quiet: {flux_class(flux)} level")
    st.caption(f"Last reading {last:%d %b %H:%M} IST. Source: NOAA GOES, not Aditya-L1.")
    d = pd.DataFrame({"time": s.index.tz_convert("Asia/Kolkata").tz_localize(None), "flux": s.values})
    st.altair_chart(alt.Chart(d).mark_line().encode(
        x=alt.X("time:T", title="IST", axis=alt.Axis(format="%H:%M")),
        y=alt.Y("flux:Q", scale=alt.Scale(type="log"), title="W/m²"),
    ).properties(height=360), width="stretch")

if page == "Live (GOES)":
    st.subheader("Live solar X-ray monitor")
    live_panel()
    st.stop()

if "pos" not in st.session_state:
    st.session_state.pos = len(times) // 2

def jump(starts):
    later = [times.searchsorted(t) for t in starts if t > times[st.session_state.pos]]
    later = [p for p in later if st.session_state.pos < p < len(times)]
    st.session_state.pos = int(later[0]) if later else 0

c1, c2, c3 = st.columns([6, 1, 1])
c1.slider("Replay position", 0, len(times) - 1, key="pos")
c2.button("Next flare ⏭", on_click=jump, args=(list(soft_ev.start),))
c3.button("Next alert 🔔", on_click=jump, args=([a["issued"] for a in alerts],))

i = st.session_state.pos
now = times[i]
window = df.loc[now - pd.Timedelta("3h"): now]
live = soft_ev[(soft_ev.start <= now) & (soft_ev.end >= now)]
gap = bool(window.iloc[-10:].isna().mean().max() > 0.3)
label, started = "None", ""
if len(live):
    start = live.start.iloc[-1]
    base = df.soft[start - pd.Timedelta("20min"): start].min()
    label = class_name(df.soft[start:now].max() - base, fit) if fit else "?"
    started = f"Started {start + IST:%I:%M %p}"
if gap:
    risk, msg = "NO DATA", "Data gap: no reliable nowcast or forecast."
elif len(live):
    risk = "HIGH" if label[0] in "MX" else "MODERATE"
    msg = f"Flare in progress, estimated class so far {label}."
elif on.iloc[i]:
    risk, msg = "ELEVATED", (f"Chance of a C-class or stronger flare reached {best['thr']:.0%} "
                             "in the last 10 minutes.")
else:
    risk, msg = "LOW", "No flare detected and no alert."
color = COLORS[risk]
day = sun_elevation(now) > 0

st.markdown(f'<div class="hero"><h3 style="color:#fff;margin:0">Solar Flare Early Warning</h3>'
            f'Aditya-L1 · SoLEXS + HEL1OS · {now + IST:%d %b %Y, %I:%M %p} IST</div><br>',
            unsafe_allow_html=True)

if page == "Dashboard":
    k = st.columns(5)
    card(k[0], "Risk level", risk, "from nowcast and forecast", color)
    card(k[1], "Current flare (estimate)", label, started, "#ef6c00")
    value = "n/a" if gap or len(live) else f"{chances[30].iloc[i]:.0%}"
    card(k[2], "New flare in 30 min", value, "rough model estimate")
    right = f"{best['hit_rate']:.0%}" if alerts else "n/a"
    card(k[3], "Alerts right in testing", right, "measured, not a confidence", "#1f9d55")
    lead = ablation.loc["soft_hard", "median_lead_min"]
    card(k[4], "Typical warning time", f"{lead:.0f} min" if lead > 0 else "n/a", "before flare peak, in testing", "#6d28d9")

    main, side = st.columns([3, 1])
    with main:
        st.markdown("##### X-ray light curves (last 3 hours, IST)")
        long = window.rename(columns={"soft": "SoLEXS soft", "hard": "HEL1OS hard"})
        long = long.rename_axis("time").reset_index().melt("time", var_name="channel", value_name="counts")
        long["time"] += IST
        long["counts"] = long.counts.clip(lower=0.05)
        st.altair_chart(alt.Chart(long).mark_line().encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M", tickCount=12)),
            y=alt.Y("counts:Q", scale=alt.Scale(type="log"), title="counts (log scale)"),
            color=alt.Color("channel:N", scale=alt.Scale(range=["#d32f2f", "#1f5fd0"]),
                            legend=alt.Legend(orient="top", title=None)),
        ).properties(height=330), width="stretch")
    with side:
        card(st, "⚠️ Alert summary", risk, msg, color)
        card(st, "India impact", "Daylight" if day else "Night",
             "M/X flares can disrupt HF radio" if day else "Direct HF blackout unlikely")

    a, b, c = st.columns(3)
    with a:
        st.markdown("##### Flare probability forecast")
        if gap or len(live):
            st.info("Paused during flares and data gaps.")
        else:
            f = pd.DataFrame({"minutes": [15, 30, 60], "chance": [chances[h].iloc[i] for h in (15, 30, 60)]})
            st.altair_chart(alt.Chart(f).mark_line(point=True).encode(
                x=alt.X("minutes:O", title="minutes ahead", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("chance:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            ).properties(height=230), width="stretch")
    past = soft_ev[(soft_ev.start <= now) & (soft_ev.start > now - pd.Timedelta("24h"))]
    classes = [label if e.end >= now else str(e.est_class) for e in past.itertuples()]
    with b:
        st.markdown("##### Flares detected, last 24 h")
        if classes:
            d = pd.Series([x[0] for x in classes]).value_counts().rename_axis("class").reset_index(name="flares")
            st.altair_chart(alt.Chart(d).mark_arc(innerRadius=55).encode(
                theta="flares:Q", color="class:N", tooltip=["class", "flares"]
            ).properties(height=230), width="stretch")
        else:
            st.info("None.")
    with c:
        st.markdown("##### What the data shows")
        for col, name in [("soft", "Soft X-rays"), ("hard", "Hard X-rays")]:
            s = window[col].iloc[-15:].dropna()
            if len(s) > 1:
                ch = (s.iloc[-1] + 1) / (s.iloc[0] + 1) - 1
                st.write(f"{'🔺' if ch > 0.1 else '✅'} {name}: {ch:+.0%} in 15 min")
        st.caption("Observations, not the model's internal reasoning.")

    st.markdown("##### Events timeline")
    if classes:
        cols = st.columns(min(len(classes), 6))
        for col, e, x in list(zip(cols, list(past.itertuples())[-6:], classes[-6:])):
            card(col, f"{e.start + IST:%d %b %H:%M}", x, "in progress" if e.end >= now else "ended",
                 "#d32f2f" if x[0] in "MX" else "#d99a00")

elif page == "Alerts":
    seen = [a for a in alerts if a["issued"] <= now]
    rows = [{"Issued (IST)": f"{a['issued'] + IST:%d %b %H:%M}",
             "Checked against GOES": ("✅ flare followed" if a["right"] else "❌ false alarm")
             if a["checked"] <= now else "⏳ waiting"} for a in seen]
    st.subheader("Alert log")
    st.dataframe(pd.DataFrame(rows[::-1]), hide_index=True, width="stretch")

elif page == "Flare catalogue":
    st.subheader("Automated flare catalogue (times in UTC, classes estimated)")
    done = catalog[catalog.start <= now]
    st.dataframe(done, hide_index=True, width="stretch")
    st.download_button("Download CSV", done.to_csv(index=False), "flare_catalogue.csv", "text/csv")

else:
    st.subheader("Do hard X-rays help? Results on later data")
    st.dataframe(ablation.round(2), width="stretch")
    st.write("tpr = share of flares forecast; precision = share of alerts that were right; time_on = share of time an alert was on. "
             "The test set is small, so treat these as early results.")