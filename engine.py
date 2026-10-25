"""GreenCell AI engine: data, forecasting, coverage-aware optimizer, QoS guardrail, energy model.

Conventions: "load" is cell utilization in % of capacity (0-100). Time step is 1 hour.
Baseline ("conventional") = every cell Active all day, drawing power that scales with its own load.
"""
import os, hashlib, pickle, tempfile
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

GRID = 3
N = GRID * GRID
DAYS = 28                      # 18 train days, 3 calibration days, 7 test days (after 7 warm-up days of lags)
ACTIVE, REDUCED, SLEEP = "Active", "Reduced", "Sleep"
NB = [[r2 * GRID + c2 for r2 in range(max(0, i // GRID - 1), min(GRID, i // GRID + 2))
       for c2 in range(max(0, i % GRID - 1), min(GRID, i % GRID + 2)) if r2 * GRID + c2 != i] for i in range(N)]
FEATS = ["cell", "hour", "dow", "weekend", "event", "lag1", "lag24", "lag168", "roll3"]
DEFAULTS = dict(t_high=50, t_low=20, margin=0.2, cap=85, k_sigma=3.0, p_idle=1000, p_max=2500,
                red_factor=0.75, sleep_w=100, tariff=8.0, co2=0.71, z_unc=1.0,
                wake_wh=150,        # extra energy (Wh) every time a sleeping cell is woken (radio warm-up)
                protected=())       # cell indices that must never sleep (hospital, highway, VIP / SLA sites)

# One-click operating profiles: operators think in risk appetite, not in thresholds.
PROFILES = {
    "Safe: protect service first": dict(t_high=45, t_low=15, margin=0.35, cap=75, k_sigma=2.5, z_unc=2.0),
    "Balanced (recommended)":      dict(t_high=50, t_low=20, margin=0.20, cap=85, k_sigma=3.0, z_unc=1.0),
    "Max savings":                 dict(t_high=60, t_low=30, margin=0.10, cap=90, k_sigma=3.5, z_unc=0.5),
}
DISPLAY = {ACTIVE: "Full power", REDUCED: "Eco mode", SLEEP: "Sleep"}   # plain-language names for the UI
KIND_NAMES = ["Business", "Residential", "Mixed"]

def cell_labels(csv=None):
    return [f"C{c+1}" if csv else f"C{c+1} ({KIND_NAMES[c % 3]})" for c in range(N)]

# ---------------------------------------------------------------- data
def _assemble(t, L, event):
    h, dow, day = t.hour.values, t.dayofweek.values, np.arange(len(t)) // 24
    return pd.concat([pd.DataFrame(dict(time=t, cell=c, hour=h, dow=dow, weekend=(dow >= 5).astype(int),
                                        event=event.astype(int), day=day, load=np.clip(L[c], 0, 100))) for c in range(N)],
                     ignore_index=True)

def _synthetic(seed=7):
    """SYNTHETIC traffic: business / residential / mixed cells, weekend shift, two evening events (days 11 and 25)."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-01-05", periods=DAYS * 24, freq="60min")  # starts on a Monday
    h, dow, day = t.hour.values, t.dayofweek.values, np.arange(len(t)) // 24
    bump = lambda x, m, w: np.exp(-((x - m) / w) ** 2)
    kinds = [(0.7, 0.25, 0.05), (0.3, 0.75, 0.08), (0.5, 0.5, 0.07)]
    event = np.isin(day, [11, 25]) & (h >= 18)
    L = []
    for c in range(N):
        a, b, f = kinds[c % 3]
        wk = dow >= 5
        prof = f + np.where(wk, a * 0.55, a) * bump(h, 12, 3.5) + np.where(wk, b * 1.15, b) * bump(h, 20, 3)
        L.append(80 * (0.55 + 0.45 * ((c * 5) % 9) / 8) * prof * np.where(event, 1.6, 1.0) * rng.lognormal(0, 0.06, len(t)))
    return _assemble(t, L, event)

def _from_csv(path):
    """Real data: CSV with columns time, cell, load (e.g. Milan telecom activity). Uses the 9 busiest cells and
    the first 28 days starting on a Monday. Loads are rescaled so each cell's 99th percentile is 90%."""
    raw = pd.read_csv(path)
    missing = [c for c in ("time", "cell", "load") if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(missing)}. Expected: time, cell, load")
    raw["time"] = pd.to_datetime(raw["time"], errors="coerce")
    raw = raw.dropna(subset=["time"]).drop_duplicates(["time", "cell"])
    raw["load"] = pd.to_numeric(raw["load"], errors="coerce")
    if raw["cell"].nunique() < N:
        raise ValueError(f"CSV has {raw['cell'].nunique()} cells but at least {N} are needed")
    w = pd.pivot_table(raw, index=pd.Grouper(key="time", freq="60min"), columns="cell", values="load", aggfunc="sum")
    w = w[w.mean().nlargest(N).index].asfreq("60min").interpolate().bfill().ffill()
    start = w.index[(w.index.dayofweek == 0) & (w.index.hour == 0)]
    if len(start) == 0 or len(w.loc[start[0]:]) < DAYS * 24:
        raise ValueError(f"CSV needs at least {DAYS} days of data starting from a Monday 00:00")
    w = w.loc[start[0]:].iloc[:DAYS * 24]
    w = 90 * w / w.quantile(0.99)
    return _assemble(w.index, [w.iloc[:, c].values for c in range(N)], np.zeros(len(w)))

def make_data(csv=None):
    return _from_csv(csv) if csv else _synthetic()

def add_features(df):
    df = df.sort_values(["cell", "time"]).copy()
    g = df.groupby("cell")["load"]
    df["lag1"], df["lag24"], df["lag168"] = g.shift(1), g.shift(24), g.shift(168)
    df["roll3"] = g.transform(lambda x: x.shift(1).rolling(3).mean())
    return df.dropna().reset_index(drop=True)

# ---------------------------------------------------------------- forecasting
def _models():
    rf = RandomForestRegressor(n_estimators=150, max_depth=12, n_jobs=-1, random_state=0)
    if HAS_LGB:
        return {"Random Forest": rf, "LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0)}
    return {"Random Forest": rf, "Gradient Boosting (LightGBM not installed)": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)}

def train_all(csv=None):
    """Chronological split: train days <18, calibration 18-20 (sets guardrail sigma), hold-out test >=21."""
    raw = make_data(csv)
    df = add_features(raw)
    tr, ca, te = df[df.day < 18].copy(), df[(df.day >= 18) & (df.day < 21)].copy(), df[df.day >= 21].copy()
    rows, fitted = [], {}
    for name, m in _models().items():
        m.fit(tr[FEATS], tr["load"]); fitted[name] = m
        e = te["load"] - m.predict(te[FEATS])
        rows.append(dict(Model=name, MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean()))))
    metrics = pd.DataFrame(rows)
    best = metrics.sort_values("MAE").iloc[0]["Model"]
    e = te["load"] - te["lag24"]  # naive reference: same hour yesterday
    metrics.loc[len(metrics)] = ["Naive: same hour yesterday (reference)", float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean()))]
    ca["res"] = ca["load"] - fitted[best].predict(ca[FEATS])
    te["pred"] = np.clip(fitted[best].predict(te[FEATS]), 0, 100)
    d = te.groupby("day").agg(dow=("dow", "first"), ev=("event", "sum"))
    scen = {}
    wd = d[d.dow == 2].index
    if len(wd): scen["Normal weekday"] = int(wd[0])
    we = d[d.dow == 5].index
    if len(we): scen["Weekend"] = int(we[0])
    if d.ev.max() > 0: scen["Festival evening"] = int(d.ev.idxmax())
    return dict(test=te, metrics=metrics.round(2), best=best, sigma=ca.groupby("cell")["res"].std().values, scen=scen, labels=cell_labels(csv), raw=raw)

CACHE_VERSION = "v2"

def train_cached(csv=None):
    """Same as train_all but pickles the result on disk, keyed by data content + engine version (fast restarts)."""
    src = open(csv, "rb").read() if csv else b"synthetic-seed-7"
    import sklearn
    env = f"lgb={lgb.__version__ if HAS_LGB else 'none'};sklearn={sklearn.__version__};np={np.__version__}"   # models differ per library set
    key = hashlib.sha1(src + CACHE_VERSION.encode() + env.encode() + open(__file__, "rb").read()).hexdigest()[:16]
    path = os.path.join(tempfile.gettempdir(), f"greencell_{key}.pkl")
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        pass
    M = train_all(csv)
    try:
        with open(path, "wb") as f:
            pickle.dump(M, f)
    except Exception:
        pass
    return M

def data_quality(csv):
    """Quick quality report for an uploaded CSV (columns time, cell, load)."""
    raw = pd.read_csv(csv, parse_dates=["time"])
    miss_cols = [c for c in ("time", "cell", "load") if c not in raw.columns]
    if miss_cols:
        raise ValueError(f"CSV is missing column(s): {', '.join(miss_cols)}. Expected: time, cell, load")
    span = (raw.time.max() - raw.time.min()).total_seconds() / 86400
    return dict(rows=len(raw), cells=int(raw.cell.nunique()), start=raw.time.min(), end=raw.time.max(), days=round(span, 1),
                missing_pct=round(100 * raw.load.isna().mean(), 2), duplicates=int(raw.duplicated(["time", "cell"]).sum()),
                negatives=int((raw.load < 0).sum()), over_100=int((raw.load > 100).sum()))

def get_day(M, day):
    d = M["test"][M["test"].day == day].sort_values(["hour", "cell"])
    return d["pred"].values.reshape(24, N), d["load"].values.reshape(24, N)

# ---------------------------------------------------------------- optimizer + guardrail
def decide(pred, p, sigma=None):
    """Coverage-aware states from forecast load and neighbor headroom (cap = max safe neighbor load)."""
    st, load, shares, why, got = [None] * N, pred.copy(), {}, [""] * N, set()
    prot = set(p.get("protected", ()))
    for c in np.argsort(pred):
        if c in got or c in prot or load[c] >= p["t_low"]:
            continue
        aw = [n for n in NB[c] if st[n] != SLEEP]
        head = [max(0.0, p["cap"] - load[n]) for n in aw]
        need = load[c] * (1 + p["margin"]) + (p["z_unc"] * sigma[c] if sigma is not None else 0.0)  # uncertainty-aware margin
        if aw and sum(head) >= need:
            shares[c] = dict(zip(aw, np.array(head) / sum(head)))
            for n, w in shares[c].items():
                load[n] += w * load[c]; got.add(n)
            why[c] = (f"Sleep: forecast {pred[c]:.0f}% is below {p['t_low']}%; neighbors "
                      f"{', '.join('C%d' % (n + 1) for n in aw)} have {sum(head):.0f} pts spare (need {need:.0f} incl. forecast uncertainty).")
            load[c], st[c] = 0.0, SLEEP
    for c in range(N):
        if st[c] is None:
            st[c] = ACTIVE if load[c] >= p["t_high"] else REDUCED
            if c in got:
                why[c] = f"{DISPLAY[st[c]]}: absorbing traffic from a sleeping neighbor, expected load {load[c]:.0f}%."
            elif st[c] == ACTIVE:
                why[c] = f"Full power: forecast load {pred[c]:.0f}% is at or above {p['t_high']}%."
            elif c in prot and pred[c] < p["t_low"]:
                why[c] = "Eco mode: protected service-critical site, never put to sleep."
            else:
                why[c] = (f"Eco mode: forecast {pred[c]:.0f}% is moderate." if pred[c] >= p["t_low"]
                          else f"Eco mode: forecast {pred[c]:.0f}% is low but neighbors lack safe headroom to absorb it.")
    return st, shares, why

def apply_actual(st, shares, pred, actual, band, p, guard):
    """Apply real traffic. Guardrail (if on) wakes sleeping cells on a forecast spike or neighbor overload,
    and raises Reduced cells to Active when live load reaches T_HIGH."""
    st, notes = list(st), [""] * N
    for _ in range(2 * N):
        eff = actual.copy()
        for c in range(N):
            if st[c] == SLEEP:
                eff[c] = 0.0
                for n, w in shares[c].items():
                    eff[n] += w * actual[c]
        if not guard:
            break
        changed = False
        for c in range(N):
            if st[c] == SLEEP and actual[c] - pred[c] > band[c]:
                st[c], changed = ACTIVE, True
                area = sum(1 for n in NB[c] if actual[n] - pred[n] > 0.5 * band[n])
                tag = "CROWD EVENT: neighbors rose too" if area else "SECURITY ALERT: isolated spike, possible flood or probe"
                notes[c] = f"GUARDRAIL [{tag}]: load {actual[c]:.0f}% is {actual[c]-pred[c]:.0f} pts above forecast; cell woken."
        for n in [n for n in range(N) if st[n] != SLEEP and eff[n] > p["cap"]]:
            donors = [c for c in range(N) if st[c] == SLEEP and n in shares[c]]
            if donors:
                c = max(donors, key=lambda d: actual[d]); st[c], changed = ACTIVE, True
                notes[c] = f"GUARDRAIL: neighbor C{n+1} would reach {eff[n]:.0f}%; cell woken."
        for c in range(N):
            if st[c] == REDUCED and eff[c] >= p["t_high"]:
                st[c], changed = ACTIVE, True
                notes[c] = f"GUARDRAIL: live load {eff[c]:.0f}% needs full power."
        if not changed:
            break
    return st, eff, notes

# ---------------------------------------------------------------- energy
def power(state, load, p):
    act = p["p_idle"] + (p["p_max"] - p["p_idle"]) * np.clip(load, 0, 100) / 100
    return {ACTIVE: act, REDUCED: p["red_factor"] * act, SLEEP: p["sleep_w"]}[state]

def power_vec(state, load, p):
    """Vectorised version of power() for arrays of states / loads."""
    act = p["p_idle"] + (p["p_max"] - p["p_idle"]) * np.clip(load, 0, 100) / 100
    return np.select([state == ACTIVE, state == REDUCED], [act, p["red_factor"] * act], default=p["sleep_w"])

STATIC_SLEEP = {0, 2, 4, 6, 8}   # checkerboard of cells, fixed window

def _static(h):
    """Baseline 1: fixed schedule. Checkerboard cells sleep 01:00-05:00 every day, no forecast, no guardrail."""
    st = [SLEEP if (c in STATIC_SLEEP and 1 <= h <= 5) else ACTIVE for c in range(N)]
    shares = {}
    for c in range(N):
        if st[c] == SLEEP:
            aw = [n for n in NB[c] if st[n] != SLEEP]
            shares[c] = {n: 1 / len(aw) for n in aw}
    why = ["Static schedule: fixed 01:00-05:00 sleep window." if x == SLEEP else "Full power: outside the static sleep set or window." for x in st]
    return st, shares, why

def simulate(pred, actual, sigma, p, guard=True, surge=None, policy="ai", sec=None):
    """Run 24 hours. surge = (hour, centre_cell, extra_load_pts) adds load to that cell and its neighbors.
    sec = security.SecuritySetup (optional, policy "ai" only): telemetry is validated and traffic classified BEFORE the optimizer
    plans; untrusted / attacked / surging cells are blocked from sleeping and suspicious traffic is rate-limited (simulated).
    With sec=None the behaviour is exactly the original."""
    band = np.maximum(p["k_sigma"] * sigma, 8.0)  # spike band, floored at 8 pts
    rows = []
    guard = guard and policy != "static"
    prev = None
    for h in range(24):
        a = actual[h].copy()
        if surge and surge[0] == h:   # surge = (hour, centre_cell, extra_pts[, "area" | "isolated"])
            iso = len(surge) > 3 and surge[3] == "isolated"
            for x in ([surge[1]] if iso else [surge[1]] + NB[surge[1]]):
                a[x] = min(100.0, a[x] + surge[2])
        res, a_true, blocked = None, a, {}
        if sec is not None and policy == "ai":
            a, atk = sec.scenario.true_load(h, a); a_true = a
            tel = sec.scenario.telemetry(h, a, atk)
            sec.truth.append(dict(a=a.copy(), atk=atk.copy()))
            res = sec.engine.step(h, tel, sec.scenario.forecast(h, pred[h]), h in sec.scenario.event)
            if sec.enforce:
                a, blocked = res.mitigated(a), res.blocked          # rate-limited traffic; blocks feed the optimizer below
        if policy == "static":
            ph = pred[h]; st0, shares, why = _static(h)
        elif policy == "reactive":   # Baseline 2: no ML, uses last hour's actual load
            ph = actual[h - 1] if h > 0 else pred[0]; st0, shares, why = decide(ph, p, None)
        else:
            ph = pred[h]
            if res is not None:
                ph = sec.scenario.forecast(h, pred[h])                  # a poisoned forecast reaches the optimizer unless gated
                if sec.enforce: ph = res.ph
            ph_p = dict(p, protected=tuple(set(p.get("protected", ())) | set(blocked))) if blocked else p
            st0, shares, why = decide(ph, ph_p, sigma)
            for c, (tag, why_) in blocked.items():
                why[c] = f"SLEEP BLOCKED [{tag}]: {why_}. Now {DISPLAY[st0[c]]}."
        st, eff, notes = apply_actual(st0, shares, ph, a, band, p, guard)
        for c in range(N):
            waked = int(prev is not None and prev[c] == SLEEP and st[c] != SLEEP)   # sleep -> awake costs warm-up energy
            rows.append(dict(hour=h, cell=c, pred=pred[h][c], actual=a_true[c], eff=eff[c], state=st[c], waked=waked,
                             proposed=st0[c], reported=(res_rep(res, c, a_true)), trust=(res.trust[c].score if res else np.nan),
                             trust_status=(res.trust[c].status if res else ""), sec_label=(res.cls.cell_label.get(c, "NORMAL") if res else "NORMAL"),
                             sleep_blocked=bool(c in blocked), mitigated=bool(a[c] < a_true[c] - 1e-9),
                             reason=notes[c] or why[c], conv_w=power(ACTIVE, a_true[c], p),
                             ai_w=power(st[c], eff[c], p) + waked * p["wake_wh"]))
        prev = list(st)
    return pd.DataFrame(rows)

def res_rep(res, c, a):
    """Load the cell REPORTED this hour (NaN if missing); equals the true load when no security layer is active."""
    return float(a[c]) if res is None else float(res.reported[c])

def savings(sim, p):
    conv, ai = sim.conv_w.sum() / 1000, sim.ai_w.sum() / 1000
    kwh = conv - ai
    return dict(conv=conv, ai=ai, kwh=kwh, pct=100 * kwh / conv, inr=kwh * p["tariff"], co2=kwh * p["co2"],
                qos=int((sim.eff > p["cap"]).sum()), asleep=int((sim.state == SLEEP).sum()), wakes=int(sim.waked.sum()),
                alerts=int(sim.reason.str.contains("SECURITY ALERT").sum()))

def compare_policies(pred, actual, sigma, p, guard=True, surge=None):
    """Same day, same traffic, three policies: static schedule, reactive rule (no ML), GreenCell AI."""
    rows = []
    for name, pol, g in [("Static night schedule", "static", False), ("Reactive rule (no ML)", "reactive", guard), ("GreenCell AI", "ai", guard)]:
        r = savings(simulate(pred, actual, sigma, p, g, surge, pol), p)
        rows.append({"Policy": name, "kWh saved": round(r["kwh"], 1), "% saved": round(r["pct"], 1), "QoS risk (cell-hours)": r["qos"]})
    return pd.DataFrame(rows)

def savings_range(sim, p):
    """Min/max kWh saved across pessimistic, optimistic and current sleep/reduced-power assumptions (vectorised)."""
    st_, eff, wake = sim.state.values, sim.eff.values, p["wake_wh"] * sim.waked.sum()
    vals = []
    for sw, rf in [(0.15 * p["p_idle"], 0.85), (0.05 * p["p_idle"], 0.70), (p["sleep_w"], p["red_factor"])]:
        q = dict(p, sleep_w=sw, red_factor=rf)
        vals.append((sim.conv_w.sum() - power_vec(st_, eff, q).sum() - wake) / 1000)
    return min(vals), max(vals)

def week_summary(M, p, guard=True):
    """Run the optimizer on every hold-out day: one row per day (data-analysis view of savings over a week)."""
    rows = []
    for d in sorted(M["test"].day.unique()):
        pr, ac = get_day(M, d)
        r = savings(simulate(pr, ac, M["sigma"], p, guard), p)
        t0 = M["test"][M["test"].day == d].time.iloc[0]
        rows.append({"Day": t0.strftime("%a %d %b"), "Type": "Weekend" if t0.dayofweek >= 5 else "Weekday",
                     "kWh saved": round(r["kwh"], 1), "% saved": round(r["pct"], 1), "Rs saved": round(r["inr"]),
                     "CO2 saved (kg)": round(r["co2"], 1), "Service risk (cell-h)": r["qos"], "Sleep/wake cycles": r["wakes"]})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    M = train_all(); print(M["metrics"].to_string(index=False), "\nbest:", M["best"], "| scenarios:", M["scen"])
    for name, d in M["scen"].items():
        pr, ac = get_day(M, d); s = simulate(pr, ac, M["sigma"], DEFAULTS); r = savings(s, DEFAULTS)
        lo, hi = savings_range(s, DEFAULTS)
        assert r["kwh"] > 0 and s.state.isin([ACTIVE, REDUCED, SLEEP]).all() and not s.drop(columns=["trust"]).isna().any().any()
        print(f"{name}: saved {r['kwh']:.1f} kWh ({r['pct']:.0f}%), Rs {r['inr']:.0f}, {r['co2']:.1f} kg CO2, "
              f"QoS risk {r['qos']}, range {lo:.0f}-{hi:.0f} kWh")
    pr, ac = get_day(M, M["scen"]["Normal weekday"])
    on = savings(simulate(pr, ac, M["sigma"], DEFAULTS, True, (2, 0, 60)), DEFAULTS)
    off = savings(simulate(pr, ac, M["sigma"], DEFAULTS, False, (2, 0, 60)), DEFAULTS)
    print("surge: QoS risk guardrail ON =", on["qos"], "| OFF =", off["qos"]); assert on["qos"] < off["qos"]
    for name, d in M["scen"].items():
        pr, ac = get_day(M, d); print(name, "\n", compare_policies(pr, ac, M["sigma"], DEFAULTS).to_string(index=False))
    pr, ac = get_day(M, M["scen"]["Normal weekday"])
    iso = savings(simulate(pr, ac, M["sigma"], DEFAULTS, True, (2, 0, 60, "isolated")), DEFAULTS)
    area = savings(simulate(pr, ac, M["sigma"], DEFAULTS, True, (2, 0, 60, "area")), DEFAULTS)
    print("security alerts: isolated =", iso["alerts"], "| area =", area["alerts"]); assert iso["alerts"] >= 1 and area["alerts"] == 0
    for z in (0.0, 1.0, 2.0):
        q = dict(DEFAULTS, z_unc=z); r = savings(simulate(pr, ac, M["sigma"], q), q); print("z_unc", z, "saved", round(r["kwh"], 1), "QoS", r["qos"])
    pp = dict(DEFAULTS, protected=(0, 4))
    s2 = simulate(pr, ac, M["sigma"], pp)
    assert not (s2[s2.cell.isin([0, 4])].state == SLEEP).any(), "protected cells must never sleep"
    r0 = savings(simulate(pr, ac, M["sigma"], dict(DEFAULTS, wake_wh=0)), DEFAULTS)
    r1 = savings(simulate(pr, ac, M["sigma"], dict(DEFAULTS, wake_wh=500)), DEFAULTS)
    assert r1["kwh"] <= r0["kwh"], "wake-up energy must reduce savings"
    for name, prof in PROFILES.items():
        q = dict(DEFAULTS, **prof); r = savings(simulate(pr, ac, M["sigma"], q), q)
        print(f"profile {name}: saved {r['pct']:.0f}%, QoS risk {r['qos']}, wake-ups {r['wakes']}")
    s_ = simulate(pr, ac, M["sigma"], DEFAULTS)
    lo_, hi_ = savings_range(s_, DEFAULTS)
    assert lo_ <= savings(s_, DEFAULTS)["kwh"] + 1e-6 <= hi_ + 1e-6, "current-assumption saving must sit inside the range"
    wk = week_summary(M, DEFAULTS); assert len(wk) == 7 and (wk["kWh saved"] > 0).all(); print(wk.to_string(index=False))
    assert train_cached()["metrics"].equals(M["metrics"]) and train_cached()["raw"].shape == M["raw"].shape
    print("ALL ENGINE CHECKS PASSED")
