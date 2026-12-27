"""ENGR 490 - expected error of the leakage estimate of each district metered area (DMA).

Synthetic test of the detection design; no measured DMA data exist yet.
Part 1: error (sigma) of the monthly night-flow estimate, and the saving when these estimates guide 30 crews.
Part 2: nights needed by a CUSUM test to notice a new leak, and its false alarms.
Run:  python alarm_check.py
"""
import math

import numpy as np

from ie_model import BASE, calibrate, districts, loss, solve_greedy, split

M = 1e6; HOURS = 8760
a = dict(BASE); c = calibrate(a); L, u = districts(a, c)
n = np.maximum(1, np.round(L / 40)).astype(int); own = np.repeat(np.arange(len(L)), n); N = len(own)
l = (L / n)[own]; mean_u = (u / n)[own]
base = loss(u, L, split(L, 920), a, c).sum()
hidden = 72.3e6 / N / HOURS          # mean hidden leakage per DMA, m3/h (half of the 2025 pipe loss)
other = 72.3e6 / N / HOURS           # mean background leakage and other pipe loss, m3/h
use = (560.3 - 186.7) * 1e6 / N / HOURS   # mean consumption, m3/h
T2 = math.log(2)                     # real spread between DMAs, tau^2 (coefficient of variation 1)


def estimate(rng, m, night=0.10, cv_night=0.30, cv_back=0.30, ndf_err=0.10, meter=0.02):
    """Leakage estimate of every DMA relative to the average, from the average minimum night flow of a month."""
    k = len(m); ln = lambda cv: np.exp(rng.normal(-math.log(1 + cv ** 2) / 2, math.sqrt(math.log(1 + cv ** 2)), k))
    ndf = rng.uniform(18, 26, k) / 24                                   # leakage: daily mean / night value
    flow = (hidden * m + other * ln(cv_back)) / ndf + night * use * ln(cv_night)
    flow = flow * (1 + rng.normal(0, meter, k))
    est = (flow - night * use) * ndf * (1 + rng.normal(0, ndf_err, k)) - other
    est = np.maximum(est, 0.1 * hidden)                                 # floor: no DMA is taken as leak-free
    return est / est.mean()


if __name__ == "__main__":
    print("DMAs %d | mean hidden leakage %.1f m3/h | mean consumption %.1f m3/h" % (N, hidden, use))
    cases = {"base": {}, "night use known (AMR sample)": dict(cv_night=0.10),
             "background varies more": dict(cv_back=0.50), "background varies less": dict(cv_back=0.15),
             "night use varies more": dict(cv_night=0.50)}
    for name, kw in cases.items():
        rng = np.random.default_rng(1); sig, sav, raw = [], [], []
        for _ in range(8):
            m = np.exp(rng.normal(-T2 / 2, math.sqrt(T2), N)); m /= (np.bincount(own, m) / n)[own]
            e = estimate(rng, m, **kw); e /= (np.bincount(own, e) / n)[own]
            s = float(np.std(np.log(e / m))); rho = T2 / (T2 + s * s); sig.append(s)
            for store, x in ((sav, e ** rho), (raw, e)):
                y = solve_greedy(mean_u * x, l, 1380, a, c, step=0.2)
                store.append((base - loss(mean_u * m, l, y, a, c).sum()) / M)
        print("  %-30s sigma %.2f | saving with 30 crews: weighted %.1f, face value %.1f"
              % (name, np.mean(sig), np.mean(sav), np.mean(raw)))

    rng = np.random.default_rng(2); sd = math.hypot(0.15 * 0.10 * use, 0.5)   # night-to-night noise, m3/h
    K, H = 0.5 * sd, 6 * sd
    print("night-to-night noise %.2f m3/h" % sd)
    C = np.zeros(4000); alarms = 0
    for _ in range(3650):
        C = np.maximum(0, C + rng.normal(0, sd, len(C)) - K); hit = C > H; alarms += hit.sum(); C[hit] = 0
    print("false alarms per DMA and year %.3f | city per week %.1f" % (alarms / 40000, alarms / 40000 * N / 52))
    for q in (0.5, 1, 2, 5, 10):
        C = np.zeros(4000); t = np.full(4000, np.nan)
        for d in range(1, 1500):
            C = np.maximum(0, C + rng.normal(q, sd, len(C)) - K); t[np.isnan(t) & (C > H)] = d
            if not np.isnan(t).any():
                break
        print("  leak of %4.1f m3/h: noticed after %.0f nights (median)" % (q, np.nanmedian(t)))