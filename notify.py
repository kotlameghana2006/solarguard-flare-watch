"""Send flare notifications to your phone with ntfy (set NTFY_TOPIC).
  python notify.py live            real-time GOES, alerts at M-class and above
  python notify.py replay          past Aditya-L1 data with the ML forecast
"""
import os, sys, time
from urllib.request import urlopen
import joblib
import pandas as pd
from live import goes_live, flux_class, stale

IST = "Asia/Kolkata"

def send(text):
    print(text, flush=True)
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urlopen(f"https://ntfy.sh/{topic}", text.encode(), timeout=30)
        except OSError:
            print("(notification failed)")

def live(threshold=1e-5):
    active = False
    send("Flare monitor started (GOES live feed). Alerts at M-class and above.")
    while True:
        try:
            s = goes_live()
            now, flux = s.index[-1], s.iloc[-1]
            if stale(s):
                print("Feed is out of date; no decision.")
            elif not active and flux >= threshold:
                active = True
                send(f"FLARE NOW: {flux_class(flux)} at {now.tz_convert(IST):%d %b %H:%M} IST (GOES)")
            elif active and flux < threshold / 2:
                active = False
                send(f"Flare subsided: now {flux_class(flux)}")
        except (OSError, ValueError) as e:
            print("Feed error:", e)
        time.sleep(60)

def replay(speed=0.2):
    best = joblib.load("data/model.joblib")["soft_hard"]
    ev = pd.read_csv("data/soft_events.csv", parse_dates=["start", "end"])
    prob, quiet_since, inside = best["prob"], 99, False
    for t, p in prob.items():
        when = f"{t + pd.Timedelta('5h30min'):%d %b %Y %H:%M} IST"
        flaring = bool(((ev.start <= t) & (ev.end >= t)).any())
        if flaring and not inside:
            label = ev[(ev.start <= t) & (ev.end >= t)].start.iloc[-1]
            send(f"[REPLAY] FLARE DETECTED (SoLEXS), started {label + pd.Timedelta('5h30min'):%H:%M} IST, {when}")
        inside = flaring
        if p >= best["thr"] and not flaring:
            if quiet_since >= 10:
                send(f"[REPLAY] FORECAST: C-class or stronger may start within 30 min. {when}. "
                     f"In testing {best['hit_rate']:.0%} of alerts were right.")
                time.sleep(2)
            quiet_since = 0
        else:
            quiet_since += 1
        time.sleep(speed)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "live":
        live()
    elif mode == "replay":
        replay()
    else:
        print(__doc__)