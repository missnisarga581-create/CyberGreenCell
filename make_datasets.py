"""Generate SYNTHETIC test datasets for GreenCell AI (format: time, cell, load).

These are simulated, NOT measurements from a real operator. Archetype shapes (office, residential, transit, campus,
nightlife...) are modelled on typical published mobile-traffic patterns. Each file targets one test case.
Run:  python make_datasets.py   ->  datasets/*.csv + datasets/MANIFEST.csv + datasets/README.md
"""
import os
import numpy as np, pandas as pd

OUT = "datasets"
START = "2026-01-05"          # a Monday
bump = lambda x, m, w: np.exp(-((x - m) / w) ** 2)

# archetype: (base load %, [(peak hour, width, height)], weekend multiplier on peaks)
ARCH = {
    "office_cbd":    (4,  [(11, 3, 55), (15, 3, 50)], 0.30),
    "residential_a": (8,  [(7.5, 1.5, 20), (21, 3, 60)], 1.15),
    "residential_b": (7,  [(8, 1.5, 18), (20.5, 3, 55)], 1.10),
    "transit_hub":   (5,  [(8.5, 1.2, 55), (13, 3, 25), (18, 1.5, 60)], 0.50),
    "campus":        (5,  [(11, 3, 50), (16, 3, 40), (22, 2, 25)], 0.40),
    "retail_mixed":  (6,  [(13, 3, 35), (19, 2.5, 50)], 1.20),
    "nightlife":     (3,  [(22, 2.5, 60), (0.5, 2, 35)], 1.40),
    "industrial":    (10, [(10, 4, 35)], 0.60),
    "suburban":      (6,  [(12, 3, 25), (20, 3, 40)], 1.00),
}
IDS = [f"MUM-{1000 + 17 * i}-{s}" for i, s in enumerate("ABCABCABC")]   # realistic-looking site-sector IDs


def hourly(days=28, start=START, seed=1, noise=0.07, burst_p=0.0, holiday_days=(21,), event=True, scale=1.0,
           archetypes=None, ids=None):
    """Return a long DataFrame (time, cell, load) with hourly resolution."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=days * 24, freq="60min")
    h, dow, day = t.hour.values, t.dayofweek.values, np.arange(len(t)) // 24
    wk = (dow >= 5) | np.isin(day, holiday_days)                    # public holiday behaves like a weekend
    names = archetypes or list(ARCH)
    rows = []
    for i, name in enumerate(names):
        base, peaks, wmult = ARCH[name]
        lvl = scale * (0.85 + 0.30 * rng.random())                  # site-specific size
        load = base + sum(a * np.where(wk, wmult, 1.0) * bump(h, m, w) for m, w, a in peaks)
        if name == "nightlife":
            load = load * np.where(np.isin(dow, [4, 5]), 1.0, 0.7)  # Fri/Sat nights are the big ones
        eps = np.zeros(len(t))
        for k in range(1, len(t)):                                  # AR(1) noise: busy hours cluster
            eps[k] = 0.6 * eps[k - 1] + rng.normal(0, noise)
        daily = rng.lognormal(0, 0.04, days)[day]                   # day-to-day drift
        x = load * lvl * daily * np.exp(eps)
        if burst_p:
            x = x * np.where(rng.random(len(t)) < burst_p, rng.uniform(1.6, 2.4, len(t)), 1.0)
        if event and days > 25 and name in ("nightlife", "retail_mixed", "transit_hub"):
            x = x * np.where((day == 25) & (h >= 18), 1.7, 1.0)     # evening crowd event (Fri 30 Jan) in one area
        rows.append(pd.DataFrame({"time": t, "cell": (ids or IDS + [f"MUM-{2000 + j}-X" for j in range(40)])[i],
                                  "load": np.clip(x, 0, 100).round(2)}))
    return pd.concat(rows, ignore_index=True)


def make_all():
    os.makedirs(OUT, exist_ok=True)
    C = []                                                           # (file, df, purpose, expect, error_contains)
    base = hourly()
    C.append(("synthetic_normal_28d.csv", base, "Baseline realistic network: 9 site types, weekday/weekend pattern, a Monday holiday (26 Jan) and an evening crowd event (30 Jan).", "ok", ""))
    C.append(("synthetic_daytime_heavy.csv", hourly(seed=2, noise=0.05, archetypes=["office_cbd", "campus", "office_cbd", "campus", "office_cbd", "campus", "office_cbd", "campus", "office_cbd"]),
              "Office + campus sites: busy by day, quiet at night. Savings can only come from the night hours.", "ok", ""))
    flat = hourly(seed=3, noise=0.04, archetypes=["industrial"] * 9, scale=5.5, event=False)
    C.append(("synthetic_always_busy.csv", flat, "Heavily loaded, nearly flat traffic all day. Expect almost nothing to sleep: the optimizer must NOT force savings.", "ok", ""))
    C.append(("synthetic_bursty_noisy.csv", hourly(seed=4, noise=0.20, burst_p=0.02), "High noise and random traffic bursts. Stresses the forecaster and the safety guardrail.", "ok", ""))

    d = base.copy().sample(frac=1.0, random_state=0).reset_index(drop=True)           # shuffled order
    d = d.drop(d.sample(frac=0.015, random_state=1).index)                             # ~1.5% missing rows
    d.loc[d.sample(frac=0.003, random_state=2).index, "load"] = np.nan                 # ~0.3% empty values
    d = pd.concat([d, d.sample(frac=0.005, random_state=3)], ignore_index=True)        # ~0.5% duplicate rows
    d.loc[d.sample(6, random_state=4).index, "load"] = -5.0                            # negative sensor values
    d.loc[d.sample(4, random_state=5).index, "load"] = 250.0                           # impossible > 100 values
    C.append(("synthetic_dirty_data.csv", d, "Missing rows, empty values, duplicates, negatives, values above 100, shuffled order. Expect warnings but a successful run.", "ok", ""))

    q = base.copy(); q["time"] = pd.to_datetime(q["time"])
    parts = []
    for k in range(4):                                                                 # 15-minute rows
        p_ = q.copy(); p_["time"] = p_["time"] + pd.Timedelta(minutes=15 * k)
        p_["load"] = (p_["load"] * (1 + np.random.default_rng(10 + k).normal(0, 0.04, len(p_)))).clip(0, 100).round(2)
        parts.append(p_)
    C.append(("synthetic_15min_resolution.csv", pd.concat(parts, ignore_index=True), "15-minute data. Expect automatic resampling to hourly.", "ok", ""))

    C.append(("synthetic_starts_midweek_35d.csv", hourly(days=35, start="2026-01-07", seed=6, event=False, holiday_days=()),
              "35 days starting on a Wednesday. Expect the loader to skip ahead to the first Monday and still find 28 days.", "ok", ""))
    many = hourly(seed=7, ids=[f"MUM-{3000 + j}" for j in range(9)])
    extra = pd.concat([hourly(seed=20 + j, archetypes=["suburban"], scale=0.35, event=False, ids=[f"RURAL-{j:02d}"]) for j in range(6)])
    C.append(("synthetic_15_cells.csv", pd.concat([many, extra], ignore_index=True), "15 sites in the file (6 are very quiet rural sites). Expect the 9 busiest to be used.", "ok", ""))

    C.append(("invalid_too_short_10d.csv", hourly(days=10, seed=8, event=False), "Only 10 days. Expect a clear error asking for 28 days starting on a Monday.", "error", "28 days"))
    C.append(("invalid_midweek_28d.csv", hourly(days=28, start="2026-01-06", seed=9, event=False, holiday_days=()), "Exactly 28 days but starting on a Tuesday. Expect a clear error (no full 28 days from a Monday).", "error", "28 days"))
    C.append(("invalid_only_5_cells.csv", hourly(seed=11, archetypes=list(ARCH)[:5]), "Only 5 sites. Expect a clear error that at least 9 are needed.", "error", "at least 9"))
    wrong = base.rename(columns={"time": "timestamp", "cell": "site", "load": "value"})
    C.append(("invalid_wrong_columns.csv", wrong, "Columns are timestamp, site, value instead of time, cell, load. Expect a clear error naming the missing columns.", "error", "missing column"))

    man = []
    for f, df, why, exp, err in C:
        df.to_csv(os.path.join(OUT, f), index=False)
        man.append(dict(file=f, rows=len(df), purpose=why, expect=exp, error_contains=err))
    pd.DataFrame(man).to_csv(os.path.join(OUT, "MANIFEST.csv"), index=False)
    with open(os.path.join(OUT, "README.md"), "w") as fh:
        fh.write("# GreenCell test datasets (SYNTHETIC)\n\n**These files are simulated, not real operator measurements.** "
                 "Do not present them as field data. Use them to test the app and demonstrate behaviour; use real public datasets "
                 "(Telecom Italia, ITU 5G energy challenge) for evidence.\n\nFormat: `time, cell, load` (hourly or finer, load = % of cell capacity). "
                 "Regenerate with `python make_datasets.py` (fixed seeds, so output is reproducible).\n\n"
                 "| File | Purpose | Expected |\n|---|---|---|\n")
        for m in man:
            fh.write(f"| {m['file']} | {m['purpose']} | {'runs' if m['expect'] == 'ok' else 'clear error: ' + m['error_contains']} |\n")
        fh.write("\nRun all checks: `python run_tests.py`\n")
    return man


if __name__ == "__main__":
    for m in make_all():
        print(f"{m['file']:36s} {m['rows']:>7,} rows  expect={m['expect']}")
