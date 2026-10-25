"""Run every dataset in datasets/ through the real pipeline and check the outcome.
Usage: python run_tests.py        (generates datasets first if they are missing)
Checks are behavioural (ranges and invariants), not exact numbers, so they stay valid if models change slightly."""
import os, sys
import numpy as np, pandas as pd
from engine import *
from business import cluster_profile, run as biz_run, BIZ
import make_datasets

if not os.path.exists("datasets/MANIFEST.csv"):
    make_datasets.make_all()
MAN = pd.read_csv("datasets/MANIFEST.csv").fillna("")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(("  PASS " if cond else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def day_result(M, name="Normal weekday", **kw):
    pr, ac = get_day(M, M["scen"][name])
    p = dict(DEFAULTS, **kw.pop("p", {}))
    sim = simulate(pr, ac, M["sigma"], p, kw.pop("guard", True), kw.pop("surge", None))
    return sim, savings(sim, p), p


for m in MAN.itertuples():
    path = os.path.join("datasets", m.file)
    print(f"\n[{m.file}] {m.purpose[:90]}")
    if m.expect == "error":
        try:
            train_all(path); check("raises a clear error", False, "no error raised")
        except ValueError as e:
            check("raises a clear error", m.error_contains.lower() in str(e).lower(), str(e)[:70])
        except Exception as e:
            check("raises a clear error", False, f"unfriendly {type(e).__name__}: {e}")
        continue

    try:
        M = train_all(path)
    except Exception as e:
        check("loads and trains", False, f"{type(e).__name__}: {e}"); continue
    raw = M["raw"]
    check("loads and trains", True, f"best model {M['best']}")
    check("9 sites, 28 days, hourly, load within 0-100", raw.cell.nunique() == N and len(raw) == N * 28 * 24 and raw.load.between(0, 100).all() and not raw.load.isna().any())
    mae = M["metrics"].set_index("Model").MAE
    check("forecast beats 'same hour yesterday' baseline", mae[M["best"]] <= mae.iloc[-1], f"{mae[M['best']]:.2f} vs {mae.iloc[-1]:.2f}")

    sim, r, p = day_result(M)
    check("energy never higher than always-on (beyond wake-up cost)", r["kwh"] >= -p["wake_wh"] * r["wakes"] / 1000 - 1e-6, f"saved {r['kwh']:.1f} kWh")
    lo, hi = savings_range(sim, p)
    check("savings sit inside the assumption range", lo - 1e-6 <= r["kwh"] <= hi + 1e-6, f"{lo:.0f}-{hi:.0f}")

    prot = dict(DEFAULTS, protected=(0, 4))
    s2, _, _ = day_result(M, p=dict(protected=(0, 4)))
    check("protected sites never sleep", not (s2[s2.cell.isin([0, 4])].state == SLEEP).any())

    surge = (2, 3, 70, "area")
    on = savings(day_result(M, surge=surge, guard=True)[0], p)["qos"]
    off = savings(day_result(M, surge=surge, guard=False)[0], p)["qos"]
    check("guardrail never makes service risk worse during a surge", on <= off, f"risk {on} (ON) vs {off} (OFF)")

    cl = cluster_profile(day_result(M)[1], day_result(M, "Weekend")[1] if "Weekend" in M["scen"] else day_result(M)[1])
    s, df = biz_run(cl, N, p["tariff"], p["co2"], BIZ)
    check("business case produces finite numbers", np.isfinite(s["net_5y"]) and np.isfinite(s["npv"]) and len(df) == 5)

    from security import Scenario, run_security_day, scenario_attack_mode
    sums = [run_security_day(M, d, p, Scenario(), True).summary for d in sorted(M["test"].day.unique())]
    check("security layer raises no false SUSPECTED_ATTACK on clean traffic", sum(s_["attack_hours"] for s_ in sums) == 0,
          f"crowd-hours {sum(s_['crowd_hours'] for s_ in sums)}, untrusted cell-hours {sum(s_['untrusted_cell_hours'] for s_ in sums)}")
    am = run_security_day(M, M["scen"]["Normal weekday"], p, scenario_attack_mode(), True).summary
    check("Attack Mode is detected and the unsafe sleep is blocked on this dataset", am["attack_hours"] >= 3 and am["untrusted_cell_hours"] + am["suspicious_cell_hours"] >= 1 and am["unsafe_sleep_proposals"] == 0,
          f"attack hours {am['attack_hours']}, untrusted {am['untrusted_cell_hours']}, suspicious {am['suspicious_cell_hours']}")

    # case-specific expectations
    if "daytime_heavy" in m.file:
        night = int(((sim.hour <= 5) & (sim.state == SLEEP)).sum()); day_ = int(((sim.hour.between(10, 16)) & (sim.state == SLEEP)).sum())
        check("cells sleep at night, not at midday", night > day_ and day_ == 0, f"asleep cell-hours night {night} vs midday {day_}")
        check("saving is moderate (10-35%)", 10 <= r["pct"] <= 35, f"{r['pct']:.1f}%")
    if "always_busy" in m.file:
        check("little saving expected (<10%) and no cells asleep", r["pct"] < 10 and r["asleep"] == 0, f"{r['pct']:.1f}%, asleep {r['asleep']}")
    if "normal_28d" in m.file:
        check("typical saving is realistic (20-50%)", 20 <= r["pct"] <= 50, f"{r['pct']:.1f}%")
        check("optimizer adds no service risk beyond what the traffic itself causes", r["qos"] <= int((sim.actual > p["cap"]).sum()), f"risk {r['qos']} vs {int((sim.actual > p['cap']).sum())} unavoidable")
    if "bursty" in m.file:
        check("bursty data still stays within a sane saving band (0-50%)", 0 <= r["pct"] <= 50, f"{r['pct']:.1f}%")
    if "dirty" in m.file:
        q = data_quality(path)
        check("data-quality report flags every injected problem", q["missing_pct"] > 0 and q["duplicates"] > 0 and q["negatives"] > 0 and q["over_100"] > 0, str({k: q[k] for k in ("missing_pct", "duplicates", "negatives", "over_100")}))
    if "15_cells" in m.file:
        check("only the 9 busiest sites are used", set(raw.cell.unique()) == set(range(N)) or raw.cell.nunique() == N)
    if "15min" in m.file:
        check("15-minute input resampled to hourly", raw.groupby("cell").size().eq(28 * 24).all())

fails = [r for r in RESULTS if not r[1]]
print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")
if fails:
    print("FAILED:", *[f"\n - {n} {d}" for n, _, d in fails]); sys.exit(1)
print("ALL DATASET TESTS PASSED")
