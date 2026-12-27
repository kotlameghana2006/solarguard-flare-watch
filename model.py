"""Step 3: train soft-only vs soft+hard, and compare them honestly."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

HORIZON = 30            # minutes ahead
MIN_FLARE = "C"         # forecast C and above; set "M" if you have enough M flares

def features(df, channels):
    X = {}
    for c in channels:
        x = np.log10(df[c].clip(lower=0) + 1)
        X[f"{c}_now"] = x
        for w in (5, 15, 60):
            r = x.rolling(w, min_periods=max(2, w // 2))
            X[f"{c}_mean{w}"] = r.mean()
            X[f"{c}_std{w}"] = r.std()
            X[f"{c}_rise{w}"] = x - x.shift(w)
    if "hard" in channels:
        ratio = X["hard_now"] - X["soft_now"]
        X["hardness"] = ratio
        X["hardness_rise"] = ratio - ratio.shift(10)
    return pd.DataFrame(X, index=df.index)   # uses only past and present values

def labels(index, goes, horizon=HORIZON):
    y = pd.Series(0, index=index)
    busy = pd.Series(False, index=index)     # flare already in progress
    rank = goes.goes_class.str[0].map("ABCMX".index)
    for f in goes[rank >= "ABCMX".index(MIN_FLARE)].itertuples():
        start, peak = f.start.floor("min"), f.peak.floor("min")
        y[start - pd.Timedelta(minutes=horizon): start - pd.Timedelta("1min")] = 1
        busy[start:peak] = True
    return y, busy

def episodes(alert):
    g = (alert != alert.shift()).cumsum()
    return [seg.index for _, seg in alert[alert].groupby(g[alert])]

def score(prob, thr, goes, busy):
    held = (prob >= thr).astype(int).rolling(10, min_periods=1).max() == 1   # stops flicker
    alert = held & ~busy.reindex(prob.index)
    big = goes[goes.goes_class.str[0].map("ABCMX".index) >= "ABCMX".index(MIN_FLARE)]
    big = big[big.peak.isin(prob.index.union(big.peak)) &
              big.peak.between(prob.index[0], prob.index[-1])]
    big = big[big.peak.dt.floor("min").isin(prob.index)]   # skip flares in data gaps
    leads = []
    for f in big.itertuples():
        w = alert[f.start - pd.Timedelta(minutes=HORIZON): f.start - pd.Timedelta("1s")]
        if w.any():
            leads.append((f.peak - w.idxmax()).total_seconds() / 60)
    # a long alert counts again every HORIZON minutes, so staying "on" is not rewarded
    eps = [e[i:i + HORIZON] for e in episodes(alert) for i in range(0, len(e), HORIZON)]
    hits = sum(any(((big.start > e[0]) &
                    (big.start <= e[-1] + pd.Timedelta(minutes=HORIZON)))) for e in eps)
    tpr = len(leads) / max(len(big), 1)
    precision = hits / max(len(eps), 1)
    days = len(prob) / 1440
    return dict(flares=len(big), tpr=tpr, precision=precision, time_on=float(alert.mean()),
                false_per_day=(len(eps) - hits) / days,
                median_lead_min=float(np.median(leads)) if leads else 0.0)

def value(r):
    """F1, but only for settings whose alert is on at most 40% of the time."""
    if r["time_on"] > 0.40:
        return -r["time_on"]
    return 2 * r["tpr"] * r["precision"] / (r["tpr"] + r["precision"] + 1e-9)

if __name__ == "__main__":
    df = pd.read_parquet("data/combined.parquet")
    goes = pd.read_csv("data/goes.csv", parse_dates=["start", "peak"])
    y, busy = labels(df.index, goes)
    valid = df.soft.notna() & df.hard.notna()          # same minutes for both models
    # whole days are dealt out in turn (3 train, 1 validation, 1 test), so every
    # period of the year appears in all three
    days = sorted(df.index[valid].normalize().unique())
    if len(days) < 5:
        raise SystemExit("Need at least 5 days with both instruments.")
    role = {d: ["train", "train", "train", "val", "test"][i % 5] for i, d in enumerate(days)}
    part = np.array([role.get(d, "none") for d in df.index.normalize()])
    results, saved = {}, {}
    for name, ch in {"soft_only": ["soft"], "soft_hard": ["soft", "hard"]}.items():
        X = features(df, ch)
        use = valid & ~busy
        tr, va = use & (part == "train"), valid & (part == "val")
        if y[tr].nunique() < 2:
            raise SystemExit("Not enough flares in the training period. Add more dates.")
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                           early_stopping=False, random_state=0)
        m.fit(X[tr], y[tr])
        pv = pd.Series(m.predict_proba(X[va])[:, 1], index=df.index[va])

        def f1(t):
            r = score(pv, t, goes, busy)
            return value(r)

        thr = max(np.unique(pv.quantile(np.linspace(.7, .995, 40))), key=f1)
        te = valid & (part == "test")
        pt = pd.Series(m.predict_proba(X[te])[:, 1], index=df.index[te])
        results[name] = score(pt, thr, goes, busy)
        saved[name] = dict(prob=pt, thr=thr, model=m, hit_rate=results[name]["precision"])
    # baseline without ML: alert when soft X-rays rose over the last 10 minutes
    soft = np.log10(df.soft.clip(lower=0) + 1)
    rise = (soft - soft.shift(10)).fillna(0)
    va, te = valid & (part == "val"), valid & (part == "test")

    def rule_f1(t):
        r = score(rise[va], t, goes, busy)
        return value(r)

    t = max(np.unique(rise[va].quantile(np.linspace(.5, .995, 40))), key=rule_f1)
    results["simple_rule"] = score(rise[te], t, goes, busy)

    # probabilities at three horizons, calibrated on the validation period
    X, chances = features(df, ["soft", "hard"]), {}
    for h in (15, 30, 60):
        yh, _ = labels(df.index, goes, h)
        tr, va, te = (valid & ~busy & (part == p) for p in ("train", "val", "test"))
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                           early_stopping=False, random_state=0)
        m.fit(X[tr], yh[tr])
        def logit(s):
            q = np.clip(m.predict_proba(X[s])[:, 1], 1e-4, 1 - 1e-4)
            return np.log(q / (1 - q)).reshape(-1, 1)

        if yh[va].nunique() < 2:
            raise SystemExit("Validation period has no flares to calibrate on. Add more data.")
        cal = LogisticRegression().fit(logit(va), yh[va])   # smooth, never exactly 100%
        if h == 15:
            val15 = pd.Series(cal.predict_proba(logit(va))[:, 1], index=df.index[va])
        if h == 30:
            cal30, va30, z30 = cal, va, logit(va)
        everything = valid & (part == "test")
        chances[h] = pd.Series(cal.predict_proba(logit(everything))[:, 1],
                               index=df.index[everything])
    chances[30] = np.maximum(chances[30], chances[15])      # longer window, never less likely
    chances[60] = np.maximum(chances[60], chances[30])
    # alerts now use the same 30-minute probability that the dashboard shows
    pv = pd.Series(cal30.predict_proba(z30)[:, 1], index=df.index[va30])
    pv = np.maximum(pv, val15)

    def alert_f1(t):
        r = score(pv, t, goes, busy)
        return value(r)

    thr = float(max(np.unique(pv.quantile(np.linspace(.7, .995, 40))), key=alert_f1))
    results["soft_hard"] = score(chances[30], thr, goes, busy)
    saved["soft_hard"].update(prob=chances[30], thr=thr,
                              hit_rate=results["soft_hard"]["precision"])
    print(f"alert threshold: {thr:.0%}")
    saved["chances"] = chances
    table = pd.DataFrame(results).T
    print(table.round(2))
    table.to_csv("data/ablation.csv")
    joblib.dump(saved, "data/model.joblib")