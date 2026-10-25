# pyright: reportCallIssue=false, reportArgumentType=false, reportOperatorIssue=false, reportIndexIssue=false, reportAttributeAccessIssue=false, reportOptionalSubscript=false, reportOptionalMemberAccess=false, reportOptionalOperand=false, reportOptionalIterable=false, reportGeneralTypeIssues=false, reportReturnType=false, reportAssignmentType=false
import os, re, hashlib, tempfile
import pandas as pd, streamlit as st, plotly.graph_objects as go
import numpy as np
from engine import (DEFAULTS, DISPLAY, PROFILES, REDUCED, compare_policies, data_quality, get_day, savings, savings_range, simulate, train_cached, week_summary)
from analysis import (cell_stats, correlation, forecast_errors, key_findings, sleep_opportunity, traffic_heatmap)
import copy
from security import (ACTIVE, ATTACK, CROWD, GRID, N, NB, SEC, SEC_DOC, SLEEP, Scenario, run_security_day, scenario_attack_mode, scenario_from_surge)

st.set_page_config(page_title="GreenCell AI", page_icon="🌿", layout="wide")
COL = {ACTIVE: "#2EE6A6", REDUCED: "#FFB020", SLEEP: "#7C8DFF"}
MARGIN = dict(l=10, r=10, t=40, b=10)
CSV = os.environ.get("GREENCELL_CSV")
with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Traffic CSV (columns: time, cell, load)", type="csv")
    if up is not None:
        blob = up.getvalue()
        CSV = os.path.join(tempfile.gettempdir(), f"gc_upload_{hashlib.md5(blob).hexdigest()[:12]}.csv")
        if not os.path.exists(CSV):
            open(CSV, "wb").write(blob)

@st.cache_resource(show_spinner="Training forecasting models (first run only; later starts are instant)...")
def setup(csv):
    return train_cached(csv)
try:
    M = setup(CSV)
except Exception as e:
    st.sidebar.error(f"Could not use that file, showing synthetic data instead. Reason: {e}")
    CSV, M = None, setup(None)
KEY = CSV or "synthetic"
LAB = M["labels"]
with st.sidebar:
    st.download_button("Export data (CSV)", M["raw"][["time", "cell", "load"]].assign(load=lambda d: d.load.round(2)).to_csv(index=False),
                       "greencell_data.csv", "text/csv")

@st.cache_data(show_spinner=False, max_entries=64)
def cached_sim(_M, key, day, p, guard, surge=None):
    pr, ac = get_day(_M, day)
    return simulate(pr, ac, _M["sigma"], p, guard, surge)

@st.cache_data(show_spinner=False, max_entries=32)
def cached_compare(_M, key, day, p, guard, surge=None):
    pr, ac = get_day(_M, day)
    return compare_policies(pr, ac, _M["sigma"], p, guard, surge)

@st.cache_data(show_spinner=False, max_entries=24)
def cached_secure(_M, key, day, p, guard, surge, attack, enforce, cfg_items):
    """Real optimizer run with the security layer (trust score + classifier + gate + simulated mitigation)."""
    sc = scenario_attack_mode() if attack else Scenario()
    if surge:
        sur = scenario_from_surge(surge)
        sc.profile.update(sur.profile); sc.atk_inc.update(sur.atk_inc)
    return run_security_day(_M, day, p, sc, enforce, guard, surge, dict(cfg_items))

@st.cache_data(show_spinner=False, max_entries=16)
def cached_week(_M, key, p, guard):
    return week_summary(_M, p, guard)

for k, v in dict(hour=2, live=False, surge=None, attack=False, tamper=False).items():
    st.session_state.setdefault(k, v)

def start_attack():      # callbacks run BEFORE the widgets are built, so changing the clock here is allowed
    st.session_state.attack, st.session_state.hour, st.session_state.tamper = True, 2, False

def clear_all():
    st.session_state.surge, st.session_state.attack, st.session_state.tamper = None, False, False

# ------------------------------------------------------------------ sidebar: three simple steps
with st.sidebar:
    st.header("Scenario")
    scen = st.selectbox("Traffic profile", list(M["scen"]))
    st.header("Policy")
    profile = st.radio("Operating profile", list(PROFILES), index=1)
    protected = st.multiselect("Protected sites (never sleep)", range(N), format_func=lambda i: LAB[i])
    p = dict(DEFAULTS, **PROFILES[profile], protected=tuple(protected))
    st.header("Parameters")
    with st.expander("Optimizer"):
        guard = st.toggle("Safety guardrail (keep ON in real life)", True)
        sec_on = st.toggle("Security guardrails (trust score + attack detection)", True)
        sfx = profile[:4]
        p["t_high"] = st.slider("Full power at or above (% load)", 30, 90, p["t_high"], key=f"th_{sfx}")
        p["t_low"] = st.slider("Sleep candidate below (% load)", 5, p["t_high"] - 5, min(p["t_low"], p["t_high"] - 5), key=f"tl_{sfx}_{p['t_high']}")
        p["margin"] = st.slider("Safety margin", 0.0, 1.0, p["margin"], 0.05, key=f"mg_{sfx}")
        p["cap"] = st.slider("Max load a neighbour may take (%)", 60, 100, p["cap"], key=f"cp_{sfx}")
        p["k_sigma"] = st.slider("Spike sensitivity (x normal forecast error)", 1.0, 6.0, p["k_sigma"], 0.5, key=f"ks_{sfx}")
        p["z_unc"] = st.slider("Forecast-uncertainty weight (0 = off)", 0.0, 5.0, p["z_unc"], 0.5, key=f"zu_{sfx}")
    with st.expander("Power model"):
        p["p_idle"] = st.number_input("Idle power per cell (W)", 200, 3000, 1000, 100)
        p["p_max"] = st.number_input("Full-load power per cell (W)", 500, 6000, 2500, 100)
        p["red_factor"] = st.slider("Eco-mode power vs full power", 0.5, 1.0, 0.75, 0.05)
        p["sleep_w"] = st.number_input("Sleep power (W)", 0, 500, 100, 10)
        p["wake_wh"] = st.number_input("Energy to wake a cell (Wh)", 0, 1000, 150, 10)
        p["tariff"] = st.number_input("Electricity tariff (Rs/kWh)", 1.0, 20.0, 8.0, 0.5)
        p["co2"] = st.number_input("Grid emission factor (kg CO2/kWh)", 0.1, 1.5, 0.71, 0.01)
    with st.expander("Fault injection"):
        s_cell = st.selectbox("Where", range(N), format_func=lambda i: LAB[i])
        s_mag = st.slider("Extra load (pts)", 20, 90, 60)
        s_mode = st.radio("Type", ["Crowd event (cell + neighbours)", "Isolated spike (one cell)"])
        i1, i2, i3 = st.columns(3)
        if i1.button("⚡ Surge", type="primary"):
            st.session_state.surge = (st.session_state.hour, s_cell, s_mag, "isolated" if s_mode.startswith("Isolated") else "area")
        i2.button("🛡️ Attack", on_click=start_attack)
        i3.button("Clear", on_click=clear_all)
        if st.session_state.attack:
            st.caption("attack mode: ON")
surge = st.session_state.surge
attack = st.session_state.attack
SEC_KEYS = ("attack_thr", "crowd_thr", "trust_ok", "trust_susp", "rate_limit_to", "spike_min", "cons_gap", "mitigation")
cfg = {k: st.session_state[f"sec_{k}"] for k in SEC_KEYS if f"sec_{k}" in st.session_state}
cfg_items = tuple(sorted(cfg.items()))

# ------------------------------------------------------------------ compute
rep = cached_secure(M, KEY, M["scen"][scen], p, guard, surge, attack, sec_on, cfg_items)
sim = rep.sim
r, (lo, hi) = savings(sim, p), savings_range(sim, p)

def build_events(sim):
    ev, prev = [], {c: ACTIVE for c in range(N)}
    for h in range(24):
        d = sim[sim.hour == h].sort_values("cell")
        for x in d.itertuples():
            if x.reason.startswith("GUARDRAIL"):
                kind = ("🛡️ Security alert" if "SECURITY ALERT" in x.reason else "👥 Crowd event" if "CROWD EVENT" in x.reason
                        else "⚡ Boosted to full power" if "needs full power" in x.reason else "🛡️ Guardrail woke a cell")
                ev.append((h, kind, LAB[x.cell], re.sub(r"^GUARDRAIL\s*(\[[^\]]*\])?:?\s*", "", x.reason)))
            elif x.state == SLEEP and prev[x.cell] != SLEEP:
                ev.append((h, "😴 Went to sleep", LAB[x.cell], x.reason))
            elif x.state != SLEEP and prev[x.cell] == SLEEP:
                ev.append((h, "☀️ Woke up", LAB[x.cell], x.reason))
        prev = dict(zip(d.cell, d.state))
    icon = {"SUSPECTED ATTACK": "🚨 Suspected attack", "CROWD SURGE": "👥 Crowd surge", "TELEMETRY UNTRUSTED": "⚠️ Telemetry untrusted",
            "TELEMETRY SUSPICIOUS": "⚠️ Telemetry suspicious", "TELEMETRY UNVERIFIED": "❔ Telemetry unverified"}
    for a in rep.alerts.itertuples():
        ev.append((a.hour, icon.get(a.title, a.title), ", ".join(a.cells), f"{a.detail} -> {a.action}"))
    return pd.DataFrame(ev, columns=["hour", "Event", "Site", "Details"]).sort_values("hour", kind="stable").reset_index(drop=True)
events = build_events(sim)

BADGE = {ATTACK: "🚨", CROWD: "👥"}
def chips(r):
    """Plain status labels for one cell-hour."""
    out = []
    if r.sec_label == ATTACK: out.append("SUSPECTED ATTACK")
    elif r.sec_label == CROWD: out.append("CROWD SURGE")
    if r.trust_status in ("UNTRUSTED", "SUSPICIOUS"): out.append("TELEMETRY UNTRUSTED")
    elif r.trust_status == "UNVERIFIED": out.append("TELEMETRY UNVERIFIED")
    if r.sleep_blocked: out.append("SLEEP BLOCKED")
    if r.mitigated: out.append("MITIGATION ACTIVE")
    return " · ".join(out) or "NORMAL"

def map_fig(h):
    d = sim[sim.hour == h].sort_values("cell")
    fig = go.Figure(go.Scatter(x=d.cell % GRID, y=-(d.cell // GRID), mode="markers+text",
        text=[f"C{c+1}<br>{e:.0f}%<br>{'🚨' if l == ATTACK else '👥' if l == CROWD else '⚠️' if t in ('UNTRUSTED', 'SUSPICIOUS') else '🔒' if b else ''}"
              for c, e, l, t, b in zip(d.cell, d.eff, d.sec_label, d.trust_status, d.sleep_blocked)],
        marker=dict(size=78, color=[COL[s] for s in d.state],
                    line=dict(width=[5 if (l != "NORMAL" or t in ("UNTRUSTED", "SUSPICIOUS", "UNVERIFIED")) else 2 for l, t in zip(d.sec_label, d.trust_status)],
                              color=["#FF3B30" if l == ATTACK else "#FF9F0A" if l == CROWD else "#FF2D95" if t in ("UNTRUSTED", "SUSPICIOUS") else "#8E8E93" if t == "UNVERIFIED" else "white"
                                     for l, t in zip(d.sec_label, d.trust_status)])),
        hovertext=[f"{LAB[c]} | {chips(r)}<br>trust {r.trust:.0f}/100<br>{DISPLAY[r.state]}: {r.reason}" if r.trust == r.trust else f"{LAB[c]}<br>{DISPLAY[r.state]}: {r.reason}"
                   for c, r in zip(d.cell, d.itertuples())], hoverinfo="text",
        textfont=dict(color="#0A1A2F", size=12), showlegend=False))
    for nm, colr in [("Suspected attack", "#FF3B30"), ("Crowd surge", "#FF9F0A"), ("Telemetry untrusted", "#FF2D95")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(width=3, color=colr)), name=nm))
    for s, c in COL.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=c), name=DISPLAY[s]))
    fig.update_layout(height=360, margin=MARGIN, title=f"Network map at {h:02d}:00 (number = live load %)", legend=dict(orientation="h"),
                      xaxis=dict(visible=False, range=[-0.6, GRID - 0.4]), yaxis=dict(visible=False, range=[-GRID + 0.4, 0.6]))
    return fig

# ------------------------------------------------------------------ live panel (auto-refreshing fragment)
@st.fragment(run_every=2 if st.session_state.live else None)
def live_panel():
    if st.session_state.live:
        st.session_state.hour = (st.session_state.hour + 1) % 24     # demo: 1 tick = 1 hour of network time
    hour = st.slider("Network clock", 0, 23, key="hour", format="%02d:00")
    now, upto = sim[sim.hour == hour].sort_values("cell"), sim[sim.hour <= hour]
    kw_ai, kw_conv = now.ai_w.sum() / 1000, now.conv_w.sum() / 1000
    saved = (upto.conv_w.sum() - upto.ai_w.sum()) / 1000
    risk_now = int((now.eff > p["cap"]).sum())
    k = st.columns(5)
    k[0].metric("Power now", f"{kw_ai:.1f} kW", f"{(kw_ai - kw_conv) / kw_conv * 100:.0f}% vs always-on", delta_color="inverse")
    k[1].metric("Saved (cumulative)", f"{saved:.1f} kWh")
    k[2].metric("Cells asleep", f"{int((now.state == SLEEP).sum())}/{N}")
    k[3].metric("Service", "OK" if risk_now == 0 else f"{risk_now} over cap")
    n_bl = int(now.sleep_blocked.sum())
    sec_state = ("ATTACK SUSPECTED" if (now.sec_label == ATTACK).any() else "TELEMETRY UNTRUSTED" if now.trust_status.isin(["UNTRUSTED", "SUSPICIOUS"]).any()
                 else "CROWD SURGE" if (now.sec_label == CROWD).any() else "NORMAL")
    k[4].metric("Security", sec_state, f"{n_bl} sleep blocked" if n_bl else None, delta_color="off")
    for a in rep.alerts[rep.alerts.hour == hour].itertuples():
        msg = (f"**{a.title}** on {', '.join(a.cells)}" + (f" | risk {a.risk:.0f}/100, confidence {a.confidence:.0%}" if a.title in ("SUSPECTED ATTACK", "CROWD SURGE") else "")
               + f"\n\n{a.detail}\n\n**Response:** {a.action}")
        (st.error if a.level in ("CRITICAL", "HIGH") else st.warning if a.level == "WARNING" else st.info)(msg, icon="🚨" if a.level == "CRITICAL" else "⚠️" if a.level in ("HIGH", "WARNING") else "ℹ️")
    if surge and surge[0] == hour:
        st.warning(f"Incident active: +{surge[2]} pts at {LAB[surge[1]]}{' only' if surge[3] == 'isolated' else ' and neighbours'}. "
                   f"Guardrail is {'ON' if guard else 'OFF'}.")
    a, b = st.columns(2)
    a.plotly_chart(map_fig(hour), key="map")
    hh = sim.groupby("hour")[["conv_w", "ai_w"]].sum() / 1000
    e = go.Figure([go.Scatter(x=hh.index, y=hh.conv_w, name="Always-on", line=dict(color="#FFB020", width=3)),
                   go.Scatter(x=hh.index, y=hh.ai_w, name="GreenCell AI", line=dict(color="#2EE6A6", width=3), fill="tonexty")])
    e.add_vline(x=hour, line_dash="dash", line_color="grey")
    e.update_layout(height=360, title="Network power through the day (kW)", margin=MARGIN, legend=dict(orientation="h"))
    b.plotly_chart(e, key="power")
    st.subheader("Event log")
    feed = events[events.hour <= hour].iloc[::-1].head(8)
    if len(feed):
        st.dataframe(pd.DataFrame({"Time": feed.hour.map("{:02d}:00".format), "Event": feed.Event, "Site": feed.Site, "Details": feed.Details}), hide_index=True)
    else:
        st.caption("no events yet")
    st.subheader(f"Cell state @ {hour:02d}:00")
    st.dataframe(pd.DataFrame({"Site": [LAB[c] for c in now.cell], "Status": [chips(r) for r in now.itertuples()], "Mode": now.state.map(DISPLAY),
                               "Reported %": now.reported.round(0), "Live load %": now.eff.round(0), "Trust (0-100)": now.trust.round(0),
                               "Sleep decision": ["⛔ Blocked" if b else "😴 Asleep" if s == SLEEP else "Not sleeping" for b, s in zip(now.sleep_blocked, now.state)],
                               "Why": now.reason}), hide_index=True)
    with st.expander("Per-cell forecast vs actual"):
        cell = st.selectbox("Site", range(N), format_func=lambda i: LAB[i], key="inspect")
        d = sim[sim.cell == cell]
        f = go.Figure([go.Scatter(x=d.hour, y=d.pred, name="Forecast", line=dict(color="#2EE6A6", width=3)),
                       go.Scatter(x=d.hour, y=d.actual, name="Actual", line=dict(color="#FFB020", width=3, dash="dot"))])
        f.add_vline(x=hour, line_dash="dash", line_color="grey")
        f.update_layout(height=300, title=f"{LAB[cell]}: load (%)", margin=MARGIN, legend=dict(orientation="h"))
        st.plotly_chart(f, key="inspect_chart")

# ------------------------------------------------------------------ page
st.title("GreenCell | RAN energy optimizer")
st.caption(f"prototype | data: {'csv' if CSV else 'synthetic'} | cells: {N} | forecast model: {M['best']} | load = % of cell capacity")
t1, tsec, t4, t3 = st.tabs(["Live", "Security", "Analysis", "Model"])

with t1:
    st.toggle("Run clock (1 tick = 1 h)", key="live")
    st.code(f"day: {scen} | saved: {r['kwh']:.0f} kWh ({r['pct']:.0f}%) [{lo:.0f}-{hi:.0f}] | CO2: {r['co2']:.0f} kg | "
            f"wake cycles: {r['wakes']} | qos risk: {r['qos']} cell-h | sec alerts: {rep.summary['alerts']} | "
            f"blocked: {rep.summary['blocked_cell_hours']} cell-h | sec guardrails: {'on' if sec_on else 'off'}", language=None)
    live_panel()

# ------------------------------------------------------------------ security tab
with tsec:
    st.subheader("Security")
    b1, b2, b3 = st.columns([1, 1, 3])
    b1.button("Run attack scenario", type="primary", key="atk_run", on_click=start_attack)
    b2.button("Reset", key="atk_reset", on_click=clear_all)
    b3.caption(f"guardrails: {'on' if sec_on else 'off (detect only)'} | attack mode: {'on' if attack else 'off'} | day: {scen}")
    on = cached_secure(M, KEY, M["scen"][scen], p, guard, surge, attack, True, cfg_items)
    off = cached_secure(M, KEY, M["scen"][scen], p, guard, surge, attack, False, cfg_items)

    if attack:
        ha = next((x.hour for x in rep.steps if x.cls.label == ATTACK), None)
        hb = next((x.hour for x in rep.steps if any(t.status in ("UNTRUSTED", "SUSPICIOUS") for t in x.trust)), None)
        ca, cb = st.columns(2)
        with ca:
            st.markdown("#### A · Flood (battery drain)")
            if ha is None:
                st.warning("no attack detected at current thresholds")
            else:
                hours_a = [x.hour for x in rep.steps if x.cls.label == ATTACK]
                ha = st.selectbox("Hour", hours_a, index=len(hours_a) // 2, format_func=lambda h: f"{h:02d}:00", key="sec_ha")
                c = rep.steps[ha].cls
                m = st.columns(3)
                m[0].metric("Classification", "SUSPECTED ATTACK"); m[1].metric("Risk score", f"{c.risk:.0f}/100"); m[2].metric("Confidence", f"{c.confidence:.0%}")
                st.markdown("**Affected cells:** " + ", ".join(f"C{x + 1}" for x in c.cells))
                st.markdown("**Why it was flagged**\n" + "\n".join(f"- {x}" for x in c.reasons))
                st.markdown(f"**Mitigation:** {c.mitigation}")
                d = sim[(sim.hour == ha) & sim.cell.isin(c.cells)]
                st.dataframe(pd.DataFrame({"Site": [LAB[x] for x in d.cell], "Load under attack %": d.actual.round(0), "Load after rate limit %": d.eff.round(0),
                                           "Mode": d.state.map(DISPLAY), "Status": [chips(r) for r in d.itertuples()]}), hide_index=True)
                legit = rep.summary["legit_traffic_retained"]
                if legit is not None and sec_on:
                    st.caption(f"legit traffic retained: {legit:.0%}")
        with cb:
            st.markdown("#### B · Telemetry spoof (forced sleep)")
            if hb is None:
                st.warning("no untrusted telemetry at current thresholds")
            else:
                hours_b = [x.hour for x in rep.steps if any(t.status in ("UNTRUSTED", "SUSPICIOUS") for t in x.trust)]
                hb = st.selectbox("Hour", hours_b, index=len(hours_b) // 2, format_func=lambda h: f"{h:02d}:00", key="sec_hb")
                stp = rep.steps[hb]
                cell = next(i for i, t in enumerate(stp.trust) if t.status in ("UNTRUSTED", "SUSPICIOUS")); t = stp.trust[cell]
                row = sim[(sim.hour == hb) & (sim.cell == cell)].iloc[0]
                m = st.columns(3)
                m[0].metric("Trust score", f"{t.score:.0f}/100", t.status, delta_color="off"); m[1].metric("Reported load", f"{row.reported:.0f}%")
                m[2].metric("Neighbour median", f"{np.median([stp.reported[n] for n in NB[cell]]):.0f}%")
                st.markdown(f"**{LAB[cell]}: failed consistency checks**")
                for k_, msg in t.failed: st.markdown(f"- ✖ **{k_}**: {msg}")
                st.markdown("Passed: " + (", ".join(t.passed) or "none"))
                if sec_on:
                    st.success(f"SLEEP BLOCKED: {LAB[cell]} stays {DISPLAY[row.state]}. Planning with fallback load {stp.ph[cell]:.0f}% instead of the reported {row.reported:.0f}%.")
                else:
                    st.error(f"Guardrails OFF: the optimizer proposed **{DISPLAY[row.proposed]}** for {LAB[cell]} while its real load is {row.actual:.0f}%.")

        st.markdown("#### Guardrails on vs off (same attack)")
        rows = [("Attack hours detected", "attack_hours"), ("Untrusted cell-hours", "untrusted_cell_hours"), ("Suspicious cell-hours", "suspicious_cell_hours"), ("Unsafe sleep proposals (busy cell sent to sleep)", "unsafe_sleep_proposals"),
                ("Cells asleep while busy, after reactive wake-up", "unsafe_sleep_hours"), ("Sleep decisions blocked (cell-hours)", "blocked_cell_hours"),
                ("Rate-limited cell-hours", "mitigated_cell_hours"), ("Energy saved (kWh)", "kwh_saved"), ("Service risk (cell-hours above cap)", "qos_risk")]
        st.dataframe(pd.DataFrame({"Metric": [r_[0] for r_ in rows], "Guardrails ON": [round(on.summary[r_[1]], 1) for r_ in rows], "Guardrails OFF": [round(off.summary[r_[1]], 1) for r_ in rows]}), hide_index=True)
    else:
        st.info("attack mode off: run the scenario to inject a flood (01:00-04:00) and a telemetry spoof (19:00-21:00)")

    tz = sim.pivot(index="cell", columns="hour", values="trust")
    hz = go.Figure(go.Heatmap(z=tz.values, x=list(tz.columns), y=[LAB[c] for c in tz.index], zmin=0, zmax=100, colorscale="RdYlGn", colorbar=dict(title="Trust")))
    hz.update_layout(height=340, margin=MARGIN, title="Telemetry trust score (0-100) by site and hour", xaxis=dict(title="Hour", dtick=2))
    st.plotly_chart(hz, key="trust_heat")
    if len(rep.alerts):
        al = rep.alerts.copy(); al["cells"] = al.cells.map(", ".join); al["hour"] = al.hour.map("{:02d}:00".format)
        st.markdown("#### Security alerts"); st.dataframe(al.round(1), hide_index=True)

    st.markdown("#### Audit log (hash chain)")
    log = rep.audit
    v = log.verify()
    (st.success if v["ok"] else st.error)(v["message"] + " [SHA-256]")
    if len(log.entries):
        ent = pd.DataFrame(log.entries)
        st.dataframe(ent[["seq", "ts", "cell", "classification", "trust", "decision", "tag", "explanation", "prev_hash", "hash"]].assign(
            prev_hash=ent.prev_hash.str[:10], hash=ent.hash.str[:10]), hide_index=True, height=240)
        t1c, t2c, t3c = st.columns(3)
        t1c.download_button("Export log (JSONL)", log.to_jsonl(), "greencell_audit_log.jsonl", "application/jsonl")
        if t2c.button("Simulate tamper"):
            st.session_state.tamper = True
        if t3c.button("Restore"):
            st.session_state.tamper = False
        if st.session_state.tamper:
            bad = copy.deepcopy(log)
            i = next((j for j, e in enumerate(bad.entries) if e["decision"] == "SLEEP_BLOCKED"), 0)
            old = bad.entries[i]["decision"]; bad.entries[i]["decision"] = "SLEEP_ALLOWED"
            vv = bad.verify()
            st.error(f"Tampered copy: entry {i} changed from {old} to SLEEP_ALLOWED -> verification FAILED at entry {vv['first_bad']}. {vv['message']}")

    with st.expander("Thresholds"):
        c1, c2 = st.columns(2)
        c1.slider("Attack score needed (0-100)", 30, 100, SEC["attack_thr"], key="sec_attack_thr")
        c1.slider("Crowd score needed (0-100)", 30, 100, SEC["crowd_thr"], key="sec_crowd_thr")
        c1.slider("Spike size that triggers analysis (pts)", 10, 50, int(SEC["spike_min"]), key="sec_spike_min")
        c2.slider("Trust score: TRUSTED at or above", 50, 95, SEC["trust_ok"], key="sec_trust_ok")
        c2.slider("Trust score: UNTRUSTED below", 10, 69, SEC["trust_susp"], key="sec_trust_susp")
        c2.slider("Max reported-vs-traffic gap (pts)", 10, 50, int(SEC["cons_gap"]), key="sec_cons_gap")
        c1.slider("Throttle suspicious sources to (fraction)", 0.0, 0.5, SEC["rate_limit_to"], 0.05, key="sec_rate_limit_to")
        c2.checkbox("Rate-limit suspicious traffic (simulated)", SEC["mitigation"], key="sec_mitigation")
        st.dataframe(pd.DataFrame({"Threshold": list(SEC_DOC), "Default": [SEC[k_] for k_ in SEC_DOC], "Meaning": list(SEC_DOC.values())}), hide_index=True)

# ------------------------------------------------------------------ data analysis
with t4:
    st.subheader("Analysis")
    week = cached_week(M, KEY, p, guard)
    raw = M["raw"]
    if CSV:
        try:
            q = data_quality(CSV)
            k = st.columns(5)
            k[0].metric("Rows", f"{q['rows']:,}"); k[1].metric("Sites in file", q["cells"]); k[2].metric("Days covered", q["days"])
            k[3].metric("Missing values", f"{q['missing_pct']}%"); k[4].metric("Duplicate rows", q["duplicates"])
            if q["missing_pct"] or q["duplicates"] or q["negatives"] or q["over_100"]:
                st.warning(f"Data issues found: {q['missing_pct']}% missing, {q['duplicates']} duplicates, {q['negatives']} negative loads, {q['over_100']} loads above 100. "
                           "(dedup, interpolate, clip 0-100 applied)")
            if q["cells"] > N:
                st.info(f"The file has {q['cells']} sites; the {N} busiest are analysed.")
        except Exception as e:
            st.warning(f"Could not read data-quality details: {e}")
    else:
        st.caption("source: synthetic")
    st.markdown("**Findings**")
    for line in key_findings(raw, M, p, LAB, week):
        st.markdown(f"- {line}")

    st.markdown("### Traffic")
    a, b = st.columns([3, 2])
    sel = a.selectbox("Site", range(-1, N), format_func=lambda i: "All sites (average)" if i < 0 else LAB[i], key="an_site")
    hm = traffic_heatmap(raw, None if sel < 0 else sel)
    f = go.Figure(go.Heatmap(z=hm.values, x=list(hm.columns), y=list(hm.index), colorscale="Viridis", colorbar=dict(title="Load %")))
    f.update_layout(height=320, margin=MARGIN, title="Average load by weekday and hour", xaxis=dict(title="Hour", dtick=2))
    a.plotly_chart(f, key="an_heat")
    stats = cell_stats(raw, LAB)
    b.markdown("&nbsp;")
    b.dataframe(stats, hide_index=True, height=320)

    st.markdown("### Forecast error (hold-out week)")
    by_hour, by_cell, resid = forecast_errors(M, LAB)
    a, b = st.columns(2)
    fe = go.Figure(go.Bar(x=by_hour.index, y=by_hour.values, marker_color="#7C8DFF"))
    fe.update_layout(height=280, margin=MARGIN, title="Average forecast error by hour (points)", xaxis=dict(title="Hour", dtick=2))
    a.plotly_chart(fe, key="an_err_hour")
    fr = go.Figure(go.Histogram(x=resid.values, nbinsx=40, marker_color="#2EE6A6"))
    fr.update_layout(height=280, margin=MARGIN, title="Forecast error distribution (actual minus forecast)")
    b.plotly_chart(fr, key="an_resid")
    st.dataframe(by_cell, hide_index=True)
    st.caption("bias > 0: under-predicts | bias < 0: over-predicts")

    st.markdown("### Sleep opportunity")
    opp, grid = sleep_opportunity(M, p, LAB)
    so = go.Figure(go.Heatmap(z=grid.values, x=list(grid.columns), y=list(grid.index), colorscale="Blues", colorbar=dict(title="% of days")))
    so.update_layout(height=340, margin=MARGIN, title=f"Share of days each site is forecast below {p['t_low']}% load, by hour", xaxis=dict(title="Hour", dtick=2))
    st.plotly_chart(so, key="an_sleep")

    st.markdown("### Weekly savings")
    wk = go.Figure([go.Bar(x=week.Day, y=week["kWh saved"], name="kWh saved", marker_color="#2EE6A6")])
    wk.update_layout(height=280, margin=MARGIN, title=f"Energy saved per day ({profile.split(':')[0].split(' (')[0]} profile)")
    a, b = st.columns([2, 3])
    a.plotly_chart(wk, key="an_week")
    b.dataframe(week, hide_index=True)
    st.caption(f"week total: {week['kWh saved'].sum():.0f} kWh | {week['CO2 saved (kg)'].sum():.0f} kg CO2")

    st.markdown("### Site correlation")
    cr = correlation(raw, LAB)
    cg = go.Figure(go.Heatmap(z=cr.values, x=list(cr.columns), y=list(cr.index), zmin=-1, zmax=1, colorscale="RdBu", colorbar=dict(title="Correlation")))
    cg.update_layout(height=380, margin=MARGIN, title="Load correlation between sites")
    st.plotly_chart(cg, key="an_corr")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Week summary (CSV)", week.to_csv(index=False), "greencell_week.csv", "text/csv")
    d2.download_button("Site statistics (CSV)", stats.to_csv(index=False), "greencell_site_stats.csv", "text/csv")
    d3.download_button("Forecast errors (CSV)", by_cell.to_csv(index=False), "greencell_forecast_errors.csv", "text/csv")

# ------------------------------------------------------------------ under the hood
with t3:
    st.subheader("Pipeline")
    st.code("forecast(t+1) -> optimizer(neighbour headroom) -> guardrail(live vs forecast) -> trust/attack gate -> decision log", language=None)
    st.subheader("Policy comparison (same day, same traffic)")
    cmp = cached_compare(M, KEY, M["scen"][scen], p, guard, surge)
    q1, q2 = st.columns(2)
    q1.dataframe(cmp, hide_index=True)
    cf = go.Figure(go.Bar(x=cmp["Policy"], y=cmp["kWh saved"], marker_color=["#FFB020", "#7C8DFF", "#2EE6A6"], text=cmp["kWh saved"], textposition="outside"))
    cf.update_layout(height=280, title="Energy saved per day (kWh)", margin=MARGIN, yaxis=dict(visible=False))
    q2.plotly_chart(cf)
    st.caption("static: fixed checkerboard sleep 01:00-05:00 | reactive: last-hour load instead of forecast")
    sim["code"] = sim.state.map({ACTIVE: 2, REDUCED: 1, SLEEP: 0})
    code = sim.pivot(index="cell", columns="hour", values="code")
    t = go.Figure(go.Heatmap(z=code.values, x=list(code.columns), y=[LAB[c] for c in code.index], showscale=False, zmin=0, zmax=2,
                             colorscale=[[0, COL[SLEEP]], [0.5, COL[REDUCED]], [1, COL[ACTIVE]]]))
    t.update_layout(height=340, title="Cell mode by hour (indigo = sleep, amber = eco, green = active)", margin=MARGIN)
    st.plotly_chart(t)
    st.subheader("Forecast metrics (hold-out week)")
    st.dataframe(M["metrics"], hide_index=True)
    st.caption(f"best by MAE: {M['best']} | naive = same hour yesterday")
    st.subheader("Limits")
    st.markdown("- load-only model: no handover / interference / coverage-hole modelling\n"
                "- neighbours = grid, not real topology\n"
                "- security telemetry (users, sources, signalling) is synthetic; thresholds uncalibrated\n"
                "- rate limiting simulated; audit log is tamper-evident, not tamper-proof\n"
                "- forecast adds ~3% over a reactive rule on synthetic data; most saving is from the optimizer")