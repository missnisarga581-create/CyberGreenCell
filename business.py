"""GreenCell AI business model: turns the simulated 9-cell cluster into an operator-level P&L.

Logic: energy saved per cluster-day (from the engine) -> scale to the operator's eligible fleet -> haircut for
real-world slippage -> money. Costs: vendor fee (per site or gain-share), integration, a service-risk provision.
All inputs are editable ASSUMPTIONS, not measurements.
"""
import pandas as pd

YEARS = 5
RAMPS = {
    "Pilot then scale (20% / 60% / 100%)": [0.2, 0.6, 1, 1, 1],
    "Fast rollout (100% from year 1)": [1, 1, 1, 1, 1],
    "Cautious (10% / 25% / 50% / 75% / 100%)": [0.1, 0.25, 0.5, 0.75, 1],
}
BIZ = dict(sites=500, cells_per_site=3, eligible=0.5, realisation=0.8, pricing="Per site per month",
           fee_site_month=1500, gain_share=0.25, integration_per_site=8000, carbon_price=1000,
           risk_provision=0.05, risk_hour_cost=200, tariff_growth=0.04, discount=0.10,
           ramp="Pilot then scale (20% / 60% / 100%)")


def fmt_inr(x):
    """Indian-style money: Rs 2.31 Cr, Rs 45.0 L, Rs 8,200."""
    sign, x = ("-" if x < 0 else ""), abs(x)
    if x >= 1e7: return f"{sign}Rs {x / 1e7:.2f} Cr"
    if x >= 1e5: return f"{sign}Rs {x / 1e5:.1f} L"
    return f"{sign}Rs {x:,.0f}"


def cluster_profile(wd, we):
    """wd / we = engine savings() dicts for a weekday and a weekend day (same cluster). Returns per-year cluster totals."""
    avg = lambda k: 365 * (5 / 7 * wd[k] + 2 / 7 * we[k])
    return dict(saved_kwh=avg("kwh"), base_kwh=avg("conv"), risk_hours=avg("qos"))


def run(cl, n_sim_cells, tariff, co2, b):
    """cl = cluster_profile(); b = BIZ-style dict. Returns (summary dict, yearly DataFrame)."""
    fleet_cells = b["sites"] * b["cells_per_site"]
    scale = fleet_cells * b["eligible"] / n_sim_cells
    saved_kwh = cl["saved_kwh"] * scale * b["realisation"]          # per year, full rollout
    base_kwh = cl["base_kwh"] * scale
    risk_hours = cl["risk_hours"] * scale
    ramp = RAMPS[b["ramp"]]
    rows, cum, prev_sites, npv = [], 0.0, 0.0, 0.0
    for y in range(YEARS):
        active = b["sites"] * ramp[y]
        esc = (1 + b["tariff_growth"]) ** y
        energy_rs = saved_kwh * ramp[y] * tariff * esc
        carbon_rs = saved_kwh * ramp[y] * co2 / 1000 * b["carbon_price"]
        provision = b["risk_provision"] * energy_rs
        risk_rs = risk_hours * ramp[y] * b["risk_hour_cost"]
        fee = (b["fee_site_month"] * 12 * active) if b["pricing"].startswith("Per site") else b["gain_share"] * energy_rs
        integ = b["integration_per_site"] * max(0.0, active - prev_sites)
        net = energy_rs + carbon_rs - provision - risk_rs - fee - integ
        cum += net
        npv += net / (1 + b["discount"]) ** (y + 1)
        rows.append({"Year": y + 1, "Sites live": round(active), "Energy saved (MWh)": saved_kwh * ramp[y] / 1000,
                     "Energy cost saved": energy_rs, "Carbon value": carbon_rs, "Service-risk provision": -(provision + risk_rs),
                     "GreenCell fee": -fee, "Integration cost": -integ, "Net benefit": net, "Cumulative": cum})
        prev_sites = active
    df = pd.DataFrame(rows)
    payback, c = None, 0.0   # months until cumulative cash turns positive; integration is paid up-front each year
    for i, r in df.iterrows():
        monthly = (r["Net benefit"] - r["Integration cost"]) / 12
        for m in range(12):
            c += (r["Integration cost"] if m == 0 else 0.0) + monthly
            if payback is None and c >= 0:
                payback = i * 12 + m + 1
        if c < 0:
            payback = None          # fell back below zero: payback only counts once cash stays positive
    invested = -df["Integration cost"].sum() - df["GreenCell fee"].sum()
    full = df.iloc[-1]
    per_site_month = (saved_kwh * tariff / max(b["sites"], 1)) / 12
    summary = dict(saved_mwh=saved_kwh / 1000, saved_pct=100 * saved_kwh / base_kwh if base_kwh else 0.0,
                   energy_rs_full=saved_kwh * tariff, co2_t=saved_kwh * co2 / 1000, net_5y=df["Net benefit"].sum(),
                   npv=npv, payback_months=payback, roi_pct=100 * df["Net benefit"].sum() / invested if invested else 0.0,
                   vendor_rev_full=-full["GreenCell fee"], saving_per_site_month=per_site_month,
                   operator_keeps=100 * (full["Net benefit"] / full["Energy cost saved"]) if full["Energy cost saved"] else 0.0)
    return summary, df


def scenarios(cl, n_sim_cells, tariff, co2, b):
    """Cautious / Expected / Optimistic: vary how many sites qualify and how much of the lab saving survives in the field."""
    rows = []
    for name, ke, kr in [("Cautious", 0.6, 0.7), ("Expected", 1.0, 1.0), ("Optimistic", 1.3, 1.1)]:
        bb = dict(b, eligible=min(1.0, b["eligible"] * ke), realisation=min(1.0, b["realisation"] * kr))
        s, _ = run(cl, n_sim_cells, tariff, co2, bb)
        rows.append({"Case": name, "Sites that qualify": f"{bb['eligible']:.0%}", "Saving that survives in the field": f"{bb['realisation']:.0%}",
                     "5-year net benefit": fmt_inr(s["net_5y"]),
                     "Payback": f"{s['payback_months']:.0f} months" if s["payback_months"] is not None else "not within 5 years"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from engine import *
    M = train_all(); P = dict(DEFAULTS)
    def day(k):
        pr, ac = get_day(M, M["scen"][k]); return savings(simulate(pr, ac, M["sigma"], P), P)
    sims = {k: day(k) for k in ("Normal weekday", "Weekend")}
    cl = cluster_profile(sims["Normal weekday"], sims["Weekend"])
    s, df = run(cl, N, P["tariff"], P["co2"], BIZ)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}); print(df.round(0).to_string(index=False))
    print(scenarios(cl, N, P["tariff"], P["co2"], BIZ).to_string(index=False))
    gs, _ = run(cl, N, P["tariff"], P["co2"], dict(BIZ, pricing="Gain-share"))
    assert s["net_5y"] > 0 and gs["net_5y"] > 0, "base case must be profitable for the operator"
    assert run(cl, N, 8, 0.71, dict(BIZ, realisation=0.4))[0]["net_5y"] < s["net_5y"], "lower realisation must lower benefit"
    assert gs["operator_keeps"] > 0, "gain-share must leave the operator with a positive share"
    print("ALL BUSINESS CHECKS PASSED")
