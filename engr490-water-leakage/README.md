# AI-Based Water Leakage Detection and Maintenance Optimization

Simulation code for a conceptual design for the drinking-water network of Ankara.
ENGR 490 term project, Group 13, TED University, Fall 2026 (SDG 6, target 6.4).

The code supports planning estimates. It uses published 2025 figures of the water utility ASKİ
and assumed parameters. The leak detection part is tested on simulated data only; no sensor data
have been collected.

## Programs

| File | What it does |
|---|---|
| `ie_model.py` | Calibrates the leak model, allocates survey crews to 25 districts and 694 district metered areas (DMAs), and tests the effect of alarm error on the plan |
| `alarm_check.py` | Simulates monthly leakage estimates and measures their error σ; tests a CUSUM alarm for new leaks |
| `uncertainty.py` | Repeats the comparison 1,000 times with six uncertain inputs drawn at random |

## Run

```
pip install -r requirements.txt
python ie_model.py
python alarm_check.py
python uncertainty.py
```

The first two programs take a few seconds and the third about half a minute.

## Main results

| Result | Value |
|---|---|
| Saving with 30 crews and the optimized district plan | 11.1 million m³ per year |
| Saving with 30 crews and reliability-weighted alarms (σ = 0.5) | 16.8 million m³ per year |
| Error of the leakage estimate in the simulated test | σ = 0.62 (0.48 to 0.77) |
| 1,000 random runs, with alarms | median 15.9, 5% to 95%: 9.6 to 24.5 million m³ per year |

Pressure control (12.8 million m³ per year) and the costs are calculated in the report, not in this code.

Weighting the estimates by their reliability matters mainly when the error is large. At the errors
found in the simulated test, weighted and unweighted estimates give nearly the same saving.

## Data

District failures, subscribers, pipe length and survey results: ASKİ annual report for 2025 (published 2026).
Water loss figures: press reports of the Court of Accounts audit for 2025.
