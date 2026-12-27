"""ENGR 490 - joint uncertainty analysis of the crew model.

Six uncertain parameters are drawn independently and uniformly from the ranges in Table D1.
Each run compares 50% more crews, guided by weighted DMA alarms, with the present plan.
Run: python uncertainty.py
"""
import numpy as np

from ie_model import BASE, calibrate, districts, dma_case, loss, split

RUNS, M = 1000, 1e6
rng = np.random.default_rng(490)
saving, district = [], []
for k in range(RUNS):
    a = dict(BASE, beta=rng.uniform(0.3, 0.7), crews=int(rng.integers(10, 31)),
             saving=rng.uniform(15e6, 45e6), w=rng.uniform(0, 1))
    c = calibrate(a); L, u = districts(a, c)
    base = loss(u, L, split(L, a["crews"] * a["weeks"]), a, c).sum()
    r, _ = dma_case(a, c, 1.5 * a["crews"], cv=rng.uniform(0.5, 1.5),
                    sigma=rng.uniform(0.25, 1.0), runs=1, seed=k)
    saving.append((base - r["weighted"]) / M); district.append((base - r["plan"]) / M)
saving, district = np.array(saving), np.array(district)
np.savetxt("uncertainty.csv", np.c_[district, saving], delimiter=",", fmt="%.3f")
for name, x in (("district plan", district), ("DMA alarms", saving)):
    print(name, "median %.1f | 5%%-95%% %.1f to %.1f | max %.1f" %
          (np.median(x), *np.percentile(x, (5, 95)), x.max()))
print("runs above 46.6:", int((saving > 46.6).sum()))
