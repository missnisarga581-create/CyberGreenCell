# 3-minute demo
1. (15s) Pitch: base stations burn near-full power at 3 AM. GreenCell sleeps quiet cells safely.
2. (30s) **Live control room**, Balanced profile. Press *Live feed*: cells sleep overnight, wake for day peaks. Point at power now vs always-on and the event feed.
3. (30s) Read one "why" row: a cell sleeps only because neighbours have spare capacity.
4. (40s) Sidebar > Incident simulator: Inject a crowd event at 02:00. Guardrail wakes cells, status stays clear. Inject an Isolated spike: red security alert.
5. (20s) Mark two sites as Protected: they never sleep (hospital / SLA story).
6. (40s) **Business case**: 500 sites, per-site fee. Read payback, 5-year net, CO2. Switch to gain-share. Show Cautious case (can be negative: we report that).
7. (15s) Close: pilot in advisory mode, then rApp on the Non-RT RIC.

# Security demo (90 seconds)
1. Sidebar > Incident simulator > press **Attack**. The clock jumps to 02:00: map rings turn red on C4 and C5, Security KPI shows SUSPECTED ATTACK, alert lists the reasons (few distinct users, concentrated sources, signalling storm) and the simulated rate limit.
2. Open the **Security** tab: Scenario A card shows risk, confidence, load before/after rate limiting. Neighbouring cells keep sleeping.
3. Drag the clock to 20:00 (Scenario B): C5 reports 2% while neighbours show ~70%. Trust score 20/100, failed checks listed, SLEEP BLOCKED. Toggle *Security guardrails* OFF in Advanced settings to show the unsafe sleep proposal it prevents.
4. Scroll to the audit log: chain verified. Press **Simulate tampering**: verification fails at the edited entry.
5. Press **Surge** to show the legitimate crowd path: everything stays awake, no throttling.

# Likely questions
- Is the attack data real? No. Users, sources and signalling are SYNTHETIC telemetry generated from load; the detector never sees the scenario's ground truth. Thresholds need tuning on real data.
- Is rate limiting real? No, simulated and source-level: only the estimated suspicious share of traffic is throttled.
- Is the log tamper-proof? No, tamper-evident: changes are detectable on verification.
- Is it real-time? The loop is simulated (1 tick = 1 hour). Production runs every 5-15 min on live KPIs; the guardrail reacts to actual load every cycle.
- Where do the numbers come from? Synthetic traffic and editable assumptions; savings shown as a range, then a field haircut in the business case.
- Does sleeping hurt coverage? Not modelled (load only). Protected sites and the guardrail reduce risk; a real rApp must also check coverage KPIs.
- Why would an operator pay? Energy is a top RAN opex line; gain-share means no savings, no fee.
- Why AI over a schedule? Static night schedule saves ~8%, ours ~35%. Most of that is the coverage-aware optimizer; the forecast adds ~3% and drives the uncertainty margin.
- Is the security alert a real detector? No, a heuristic showing how energy logic can be abused.
