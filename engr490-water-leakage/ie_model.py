"""ENGR 490 - IE part: allocation of acoustic survey crews, Ankara case.

Steady-state leak balance for zone i with c_i surveys of the whole zone per year:
    new hidden leaks per year = B_i * (r0 + p*c_i)      B_i: hidden leaks running
    water lost per year       = V * B_i                 V  : m3 per leak-year
r0 is the yearly rate at which a hidden leak surfaces and is repaired anyway.

Decision: integer crew-weeks y_i.  c_i = S*y_i/L_i.
Run:  python ie_model.py
"""
import csv
import heapq
import math

import numpy as np
from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model

# ---------------------------------------------------------------- data (ASKI 2025)
FAIL = dict(Haymana=6155, Kalecik=3422, Ayaş=2649, Güdül=1785, Çamlıdere=1482, Bala=2028,
            Evren=284, Nallıhan=2499, Beypazarı=4146, Kızılcahamam=2366, Elmadağ=2310,
            Şereflikoçhisar=2123, Polatlı=5162, Gölbaşı=5724, Kahramankazan=1912, Çubuk=3097,
            Akyurt=1179, Altındağ=7705, Yenimahalle=10928, Çankaya=15280, Mamak=7845,
            Sincan=5332, Pursaklar=1475, Keçiören=6495, Etimesgut=4265)
SUBS = dict(Haymana=15197, Kalecik=8704, Ayaş=9880, Güdül=7204, Çamlıdere=6058, Bala=10183,
            Evren=1892, Nallıhan=16755, Beypazarı=32615, Kızılcahamam=20371, Elmadağ=22230,
            Şereflikoçhisar=21923, Polatlı=66247, Gölbaşı=80700, Kahramankazan=30158,
            Çubuk=49120, Akyurt=22267, Altındağ=187572, Yenimahalle=325825, Çankaya=482891,
            Mamak=289087, Sincan=233272, Pursaklar=66785, Keçiören=393601, Etimesgut=264445)
D = list(FAIL)
KM = 27846.0            # ASKI 2025, p. 12
PIPE_LOSS = 144.644e6   # m3/yr, pipe failures in transmission and distribution
FINDS = 5500.0          # ASKI 2025, p. 120
SAVING = 30e6           # m3/yr, ASKI 2025, p. 120

# ---------------------------------------------------------------- assumptions
BASE = dict(beta=0.50,     # share of pipe loss that crews can hear and find
            crews=20,      # current survey crews (not published)
            weeks=46, days=5, kmday=3.0,
            p=0.70,        # share of leaks found in one pass
            w=0.50,        # length proxy: w*failure share + (1-w)*subscriber share
            saving=SAVING,
            floor=0.25, cap=4.0)     # min / max surveys of a zone per year


def calibrate(a):
    """Three unknowns (B, V, r0) from three figures: hidden loss, finds, saving."""
    S = a["days"] * a["kmday"]
    h = a["p"] * S * a["weeks"] * a["crews"] / KM      # removals per leak-year by survey
    H = a["beta"] * PIPE_LOSS
    B = FINDS / h
    V = H / B
    r0 = FINDS * V / a["saving"]
    return dict(S=S, h=h, H=H, B=B, V=V, r0=r0, U=B * (r0 + h))


def districts(a, c):
    f = np.array([FAIL[d] for d in D], float); f /= f.sum()
    s = np.array([SUBS[d] for d in D], float); s /= s.sum()
    L = KM * (a["w"] * f + (1 - a["w"]) * s)
    # leaks arise in proportion to repaired failures; rescaled so that the present
    # length-proportional survey reproduces the calibrated totals exactly
    return L, c["U"] * f


def loss(u, L, y, a, c):
    return c["V"] * u / (c["r0"] + a["p"] * c["S"] * np.asarray(y, float) / L)


def bounds(L, a, c):
    lo = np.ceil(a["floor"] * L / c["S"]).astype(int)
    hi = np.maximum(lo, np.floor(a["cap"] * L / c["S"]).astype(int))
    return lo, hi


def solve_mip(u, L, budget, a, c):
    """Exact linearisation: z[i,n]=1 if zone i receives its n-th crew-week."""
    lo, hi = bounds(L, a, c)
    m = pywraplp.Solver.CreateSolver("SCIP")
    y = [m.IntVar(int(lo[i]), int(hi[i]), "") for i in range(len(L))]
    obj, z = [], []
    for i in range(len(L)):
        ns = range(int(lo[i]) + 1, int(min(hi[i], lo[i] + budget)) + 1)
        g = loss(u[i], L[i], np.arange(lo[i], lo[i] + len(ns) + 1), a, c)
        zi = [m.BoolVar("") for _ in ns]
        m.Add(y[i] == int(lo[i]) + sum(zi))
        obj += [(g[k] - g[k + 1]) * zi[k] for k in range(len(zi))]
        z.append(zi)
    m.Add(sum(y) <= int(budget))
    m.Maximize(sum(obj))
    st = m.Solve()
    assert st == pywraplp.Solver.OPTIMAL, st
    return np.array([round(v.solution_value()) for v in y])


def solve_greedy(u, L, budget, a, c, step=1.0):
    """Marginal analysis (Fox 1966): exact because the saving is concave in y."""
    lo, hi = bounds(L, a, c)
    lo = np.ceil(a["floor"] * L / c["S"] / step); hi = np.maximum(lo, np.floor(a["cap"] * L / c["S"] / step))
    k = a["p"] * c["S"] * step / L
    y = lo.copy()
    f = lambda i, n: u[i] / (c["r0"] + k[i] * n)
    H = [(-(f(i, y[i]) - f(i, y[i] + 1)), i) for i in range(len(L)) if y[i] < hi[i]]
    heapq.heapify(H)
    left = int(budget / step - y.sum())
    while left > 0 and H:
        _, i = heapq.heappop(H)
        y[i] += 1; left -= 1
        if y[i] < hi[i]:
            heapq.heappush(H, (-(f(i, y[i]) - f(i, y[i] + 1)), i))
    return y * step


def split(weights, budget):
    """Proportional rule rounded to whole crew-weeks (largest remainder)."""
    x = budget * weights / weights.sum(); y = np.floor(x)
    for i in np.argsort(-(x - y))[: int(round(budget - y.sum()))]:
        y[i] += 1
    return y


# ---------------------------------------------------------------- DMA level
def dma_case(a, c, crews, cv=1.0, sigma=0.5, km=40.0, runs=20, seed=1, gain=1.0, truth=None):
    """Mean annual loss (m3) when crews are assigned to DMAs of about 40 km, planned in crew-days.
    Returns dict: district plan only, raw alarm, reliability-weighted alarm, perfect information.
    truth: real new hidden leaks per district, if they differ from what the plan assumes."""
    L, u = districts(a, c)
    budget = crews * a["weeks"]
    yd = solve_greedy(u, L, budget, a, c)
    n = np.maximum(1, np.round(L / km)).astype(int)
    owner = np.repeat(np.arange(len(L)), n)
    l = (L / n)[owner]; mean = (u / n)[owner]
    t2 = math.log(1 + cv ** 2); out = {k: [] for k in ("plan", "raw", "weighted", "perfect")}
    rng = np.random.default_rng(seed)
    cg = dict(c)
    for _ in range(runs):
        m = np.exp(rng.normal(-t2 / 2, math.sqrt(t2), len(l)))
        m /= (np.bincount(owner, m) / n)[owner]              # keep each district total
        true = (mean if truth is None else (truth / n)[owner]) * m
        est = m * np.exp(rng.normal(0, sigma, len(l)))        # detector output, noisy
        r = t2 / (t2 + sigma ** 2) if sigma > 0 else 1.0      # reliability of the alarm
        post = np.exp(r * np.log(est) + (1 - r) * (-t2 / 2) + (1 - r) * t2 / 2)
        cov = (yd / L)[owner] * l
        out["plan"].append(loss(true, l, cov, a, c).sum())
        cg["S"] = c["S"] * gain
        for key, sig in (("raw", mean * est), ("weighted", mean * post), ("perfect", true)):
            y = solve_greedy(sig, l, budget, a, cg, step=0.2)      # crew-days
            out[key].append(loss(true, l, y, a, cg).sum())
    return {k: float(np.mean(v)) for k, v in out.items()}, len(l)


def calendar(y, crews, weeks):
    """Spread each district's crew-weeks evenly over the year (CP-SAT)."""
    m = cp_model.CpModel(); n = len(y); y = [int(v) for v in y]
    x = [[m.NewIntVar(0, crews, "") for _ in range(weeks)] for _ in range(n)]
    dev = m.NewIntVar(0, 10 ** 6, "")
    for t in range(weeks):
        m.Add(sum(x[i][t] for i in range(n)) <= crews)
    for i in range(n):
        m.Add(sum(x[i]) == y[i])
        for t in range(weeks):                                 # cumulative work vs even pace
            e = weeks * sum(x[i][: t + 1]) - y[i] * (t + 1)
            m.Add(e <= dev); m.Add(-e <= dev)
    m.Minimize(dev)
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = 60
    st = s.Solve(m)
    return [[s.Value(v) for v in row] for row in x], s.StatusName(st), s.Value(dev) / weeks


def simulate(u, L, y, a, c, n=400000, seed=3):
    """Check of the formula with individual leaks and surveys at regular intervals.
    Each leak starts at a random moment, surfaces at rate r0, and is found with
    probability p at every survey pass.  Returns annual loss in m3."""
    rng = np.random.default_rng(seed); T = L / (c["S"] * np.asarray(y, float)); tot = 0.0
    for i in range(len(L)):
        first = rng.uniform(0, T[i], n)                         # time to the next pass
        found = first + T[i] * (rng.geometric(a["p"], n) - 1)
        tot += u[i] * np.minimum(found, rng.exponential(1 / c["r0"], n)).mean()
    return c["V"] * tot

if __name__ == "__main__":
    a = dict(BASE); c = calibrate(a); L, u = districts(a, c); M = 1e6
    print("calibration", {k: round(v, 4) for k, v in c.items()}, "V m3/h", round(c["V"] / 8760, 3))
    B0 = a["crews"] * a["weeks"]
    rules = {"length": split(L, B0), "failures": split(u, B0),
             "per_subscriber": None, "optimal": solve_mip(u, L, B0, a, c)}
    rate = np.array([FAIL[d] / SUBS[d] for d in D]); lo, hi = bounds(L, a, c)
    y = np.zeros(len(L)); left = B0                              # worst rate first, up to the cap
    for i in np.argsort(-rate):
        y[i] = min(hi[i], left); left -= y[i]
    rules["per_subscriber"] = y
    print("\nrule, annual hidden loss (M m3)")
    for k, v in rules.items():
        print(f"  {k:15s}{loss(u, L, v, a, c).sum() / M:8.2f}  crew-weeks {int(v.sum())}")
    g = solve_greedy(u, L, B0, a, c)
    print("  greedy = MIP:", abs(loss(u, L, g, a, c).sum() - loss(u, L, rules['optimal'], a, c).sum()) < 1)
    print("  simulation of optimal plan:", round(simulate(u, L, rules["optimal"], a, c) / M, 2))

    base = loss(u, L, rules["length"], a, c).sum()
    print("\ncrews: saving vs today (M m3) - district plan | raw alarm | weighted alarm | perfect")
    for K in (20, 30, 40, 60, 80):
        r, nd = dma_case(a, c, K)
        same = loss(u, L, split(L, K * a["weeks"]), a, c).sum()
        print(f"  {K:3d}  length {(base - same) / M:6.2f} |", " | ".join(f"{(base - r[k]) / M:6.2f}" for k in r), "| DMAs", nd)

    print("\nalarm error sigma, 20 crews: raw / weighted saving vs district plan (M m3)")
    for s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        r, _ = dma_case(a, c, 20, sigma=s)
        print(f"  {s:4.2f}  {(r['plan'] - r['raw']) / M:6.2f}  {(r['plan'] - r['weighted']) / M:6.2f}")