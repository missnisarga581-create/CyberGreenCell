"""Data-analysis helpers: traffic patterns, forecast error, sleep opportunity, cell correlation, auto findings.
All functions are pure (DataFrame in, DataFrame out) so they are fast, testable and easy to export."""
import numpy as np, pandas as pd

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def traffic_heatmap(raw, cell=None):
    """Mean load by weekday (rows) x hour (columns); cell=None averages all cells."""
    d = raw if cell is None else raw[raw.cell == cell]
    h = d.pivot_table(index="dow", columns="hour", values="load", aggfunc="mean")
    return h.rename(index=lambda i: DOW[i])


def cell_stats(raw, labels):
    """One row per cell: average, 95th percentile, busiest hour, night vs day load, peak-to-average ratio."""
    rows = []
    for c, d in raw.groupby("cell"):
        by_h = d.groupby("hour").load.mean()
        rows.append({"Site": labels[c], "Avg load %": d.load.mean(), "P95 load %": d.load.quantile(0.95),
                     "Busiest hour": int(by_h.idxmax()), "Night avg % (00-05)": by_h.loc[0:5].mean(),
                     "Day avg % (08-20)": by_h.loc[8:20].mean(), "Peak / average": by_h.max() / d.load.mean()})
    return pd.DataFrame(rows).round(1)


def forecast_errors(M, labels):
    """Hold-out forecast error: MAE by hour, and by site (MAE, bias, 95th-percentile absolute error)."""
    t = M["test"].assign(err=lambda x: x.load - x.pred)
    t["abs"] = t.err.abs()
    by_hour = t.groupby("hour")["abs"].mean().rename("MAE")
    by_cell = t.groupby("cell").agg(MAE=("abs", "mean"), Bias=("err", "mean"), P95=("abs", lambda x: x.quantile(0.95))).round(2)
    by_cell.insert(0, "Site", [labels[c] for c in by_cell.index])
    return by_hour, by_cell.reset_index(drop=True), t.err


def sleep_opportunity(M, p, labels):
    """Share of hold-out hours each site is forecast below the sleep threshold (by site, and site x hour)."""
    t = M["test"].assign(low=lambda x: (x.pred < p["t_low"]).astype(float))
    by_cell = (t.groupby("cell").low.mean() * 100).round(1)
    by_cell.index = [labels[c] for c in by_cell.index]
    grid = t.pivot_table(index="cell", columns="hour", values="low", aggfunc="mean") * 100
    grid.index = [labels[c] for c in grid.index]
    return by_cell.rename("% of hours below sleep threshold"), grid


def correlation(raw, labels):
    """Cell-to-cell correlation of hourly load (neighbours with similar patterns share traffic less safely)."""
    w = raw.pivot_table(index="time", columns="cell", values="load")
    w.columns = [labels[c] for c in w.columns]
    return w.corr().round(2)


def key_findings(raw, M, p, labels, week):
    """Plain-language headlines generated from the data."""
    hourly = raw.groupby("hour").load.mean()
    quiet = hourly.nsmallest(4).index.sort_values()
    busiest = raw.groupby("cell").load.mean().idxmax()
    by_hour, by_cell, _ = forecast_errors(M, labels)
    opp, _ = sleep_opportunity(M, p, labels)
    out = [f"Quietest hours network-wide: **{quiet.min():02d}:00-{quiet.max() + 1:02d}:00** (average load {hourly.loc[quiet].mean():.0f}% vs peak {hourly.max():.0f}% at {hourly.idxmax():02d}:00).",
           f"Busiest site: **{labels[busiest]}**. Best sleep candidate: **{opp.idxmax()}** (below the {p['t_low']}% threshold {opp.max():.0f}% of hours).",
           f"Forecast is typically off by **{by_cell.MAE.mean():.1f} points** (worst site {by_cell.loc[by_cell.MAE.idxmax(), 'Site']}, worst hour {by_hour.idxmax():02d}:00)."]
    if len(week):
        best, worst = week.loc[week["kWh saved"].idxmax()], week.loc[week["kWh saved"].idxmin()]
        out.append(f"Best day for savings: **{best.Day}** ({best['kWh saved']} kWh); weakest: **{worst.Day}** ({worst['kWh saved']} kWh).")
        if (week["Service risk (cell-h)"] > 0).any():
            r = week[week["Service risk (cell-h)"] > 0].iloc[0]
            out.append(f"⚠️ Service risk appears on **{r.Day}** ({r['Service risk (cell-h)']} cell-hours above the load cap): check surge handling for that day type.")
    return out


if __name__ == "__main__":
    from engine import *
    M = train_cached(); L = M["labels"]; P = dict(DEFAULTS)
    assert traffic_heatmap(M["raw"]).shape == (7, 24) and traffic_heatmap(M["raw"], 0).shape == (7, 24)
    assert len(cell_stats(M["raw"], L)) == N and correlation(M["raw"], L).shape == (N, N)
    h, c, e = forecast_errors(M, L); assert len(h) == 24 and len(c) == N and len(e) == len(M["test"])
    o, g = sleep_opportunity(M, P, L); assert g.shape == (N, 24)
    for line in key_findings(M["raw"], M, P, L, week_summary(M, P)): print("-", line)
    print("ALL ANALYSIS CHECKS PASSED")
