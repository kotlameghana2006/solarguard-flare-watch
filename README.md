# SolarGuard: Aditya-L1 Solar Flare Watch

A research prototype that detects solar flares in Aditya-L1 X-ray data and tests
short-term forecasting (ISRO problem statement 15). It is **not** an official warning system.

## What it does
- **Nowcasting:** detects flares separately in SoLEXS (soft) and HEL1OS (hard, 20–60 keV)
- **Catalogue:** combines both into one flare list with an estimated class
- **Forecasting:** estimates the chance of a C-class or stronger flare in 15, 30 and 60 minutes
- **Dashboard:** replay, alert log checked against GOES, catalogue download, reliability table
- **Live monitor:** NOAA GOES soft X-rays (not Aditya-L1, and no ML forecast)
- **Notifications:** phone alerts through ntfy

## Architecture
```mermaid
flowchart TD
    A[Aditya-L1 Level-1 files<br>SoLEXS and HEL1OS] --> B[load_data.py<br>1-minute light curves]
    G[NOAA GOES flare report] --> C
    B --> C[catalog.py<br>detection, catalogue, class estimate]
    B --> D[model.py<br>30-minute forecast]
    G --> D
    C --> E[app.py<br>Streamlit dashboard]
    D --> E
    C --> N[notify.py replay<br>phone alerts]
    D --> N
    L[NOAA GOES live X-ray feed] --> V[live.py]
    V --> E
    V --> M[notify.py live<br>phone alerts]
```

The replay path uses Aditya-L1 data. The live path uses NOAA GOES only and has no ML forecast.

## Method
1. Light curves are averaged to 1-minute values. Data gaps are left empty.
2. A flare is detected from a sharp rise above the lowest level of the last 20 minutes.
3. Flare class is estimated by fitting SoLEXS counts to GOES peak flux.
4. A gradient boosting model uses past and present values only.
5. Whole days are dealt in turn: 3 for training, 1 for validation, 1 for testing. Neighbouring days share active regions, so scores may be slightly optimistic.

## Results (22–24 March, 8–10 May and September 2024)
Detection, matched within 5 minutes of the GOES peak:

| Month | C | M | X | Unmatched detections |
|---|---|---|---|---|
| March (used to tune the detector) | 18/33 | 23/25 | 1/1 | 11 of 53 |
| May (not used for tuning) | 6/9 | 36/40 | 6/6 | 34 of 82 |
| September (not used for tuning) | 83/152 | 48/55 | 2/2 | 45 of 178 |

Forecasting, 30 minutes, on held-out days (45 flares). A long alert counts again every
30 minutes.

| Model | Flares forecast | Alerts right | Time alert was on | False alerts per day | Median warning before peak |
|---|---|---|---|---|---|
| Soft only | 42% | 33% | 23% | 11 | 35 min |
| Soft + hard | 49% | 31% | 26% | 13 | 35 min |
| Simple rising-X-ray rule | 73% | 25% | 33% | 23 | 36 min |

The ML model raises fewer false alerts than the simple rule but also forecasts fewer flares,
so it is not clearly better. Adding hard X-rays made no clear difference to the forecast.

Hard X-ray timing: 44 of 313 detected flares also had a hard X-ray burst, and in all of them
it peaked before the soft X-rays (median 3 minutes). This is consistent with the known
Neupert effect. The matching allows a hard peak at most 5 minutes after the soft peak.

## Limitations
- The data covers only parts of 2024.
- Forecasting is weak: about 3 in 10 alerts were right.
- Detection finds M and X flares much more reliably than C flares.
- Class and probability values are rough estimates.
- Aditya-L1 data is downloaded and replayed, not live.

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data
Level-1 SoLEXS and HEL1OS files from ISSDC (https://data.issdc.gov.in), placed in
`data/solexs` and `data/hel1os`, or downloaded with:
```powershell
python download.py 2024-04-01 2024-04-30
```

## Run
```powershell
python load_data.py     # build data/combined.parquet
python catalog.py       # GOES labels and flare catalogue
python model.py         # train and test the forecast
python evaluate.py      # detection score by month and class
python hard_lead.py     # hard vs soft X-ray peak timing
streamlit run app.py    # dashboard
```
Notifications:
```powershell
$env:NTFY_TOPIC="your-private-topic"
python notify.py replay   # or: python notify.py live
```

## Files
| File | Purpose |
|---|---|
| download.py | Download data |
| load_data.py | Read and align both instruments |
| catalog.py | Detection, catalogue, class estimate |
| model.py | Forecast training and testing |
| evaluate.py | Detection scores |
| hard_lead.py | Hard vs soft X-ray timing |
| app.py | Dashboard |
| live.py | NOAA GOES feed |
| notify.py | Phone alerts |

## Future work
More months, especially quiet periods, fewer false alarms, and near-real-time Aditya-L1 input.

## Acknowledgements
Aditya-L1 SoLEXS and HEL1OS data: ISRO / ISSDC. Flare lists and live X-ray feed:
NOAA GOES, with flare lists obtained through HEK and SunPy.