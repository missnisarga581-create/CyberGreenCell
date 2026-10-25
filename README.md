# GreenCell AI

**Predictive, coverage-aware energy savings for 5G base stations, with a built-in defence against attacks on energy-saving AI.**

Base stations run near full power at 3 AM, even when almost nobody is connected. GreenCell forecasts traffic, puts quiet cells to sleep only when their neighbours can safely absorb the load, and wakes them instantly when demand returns. Every decision comes with a plain-language reason.

**Live demo:** _add your Streamlit link here_

---

## What it does

| Tab | What you see |
|---|---|
| **Live** | A simulated network clock with power now vs always-on, savings so far, cells asleep, an event feed and a reason for every decision. |
| **Business case** | Enter sites, cells per site, pricing (per site or gain-share) and rollout plan. Get energy, cost and CO2 savings, 5-year cash flow, NPV, ROI, payback and Cautious / Expected / Optimistic cases. |
| **Security** | Crowd-vs-attack classifier, telemetry trust score, guardrails ON vs OFF comparison and a tamper-evident audit log. |
| **Analysis** | Data-quality check, key findings, traffic heatmaps, forecast error, sleep-opportunity map and CSV exports. |
| **Model** | AI vs static schedule vs reactive rule, forecast accuracy and the honest limits. |

## Results (on synthetic data)

- A fixed night schedule saves about **8%** of energy; GreenCell saves about **35%**.
- Most of that gain comes from the coverage-aware optimizer. The ML forecast adds about 3% over a simple reactive rule and drives the uncertainty margin.
- Savings are shown as a **range**, then reduced by a field-realisation haircut in the business case.

## How it keeps the network safe

- **Operating profiles:** Safe / Balanced / Max savings, instead of raw threshold tuning.
- **Protected sites:** hospitals, highways and SLA sites never sleep.
- **Coverage redundancy:** a cell sleeps only if enough neighbours stay awake and have spare capacity.
- **Guardrail:** wakes cells on demand spikes or neighbour overload.
- **Wake-up energy cost:** flapping between sleep and awake is not free.

## Security: the new attack surface

Energy-saving AI can itself be attacked. GreenCell simulates and defends against two attacks:

- **Battery-drain attack:** a traffic flood on one or two cells keeps them awake and cancels the savings. A transparent rule-based classifier separates `NORMAL`, `CROWD_SURGE` and `SUSPECTED_ATTACK`. Only suspicious traffic is rate-limited (simulated); real crowds are never throttled.
- **Forced-sleep attack:** a busy cell reports about 2% load, or the forecast is poisoned, so the optimizer would put it to sleep. A telemetry trust score (0-100) checks consistency against the cell's neighbours and history. Cells that are not trusted cannot sleep.
- **Tamper-evident audit log:** each security decision is hash-chained with SHA-256. Editing any entry breaks verification.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

If `pip` is not found, use `python -m pip install -r requirements.txt` and `python -m streamlit run app.py`.
The first start trains the models (about 20 seconds); later starts load from cache.

### Self-tests

```bash
python engine.py          # forecasting + optimizer self-test
python business.py        # business-model self-test
python analysis.py        # data-analysis self-test
python test_security.py   # 11 security tests
python run_tests.py       # every test dataset through the full pipeline
python make_datasets.py   # regenerate synthetic datasets
```

### Using your own data

Upload a CSV in the sidebar, or set an environment variable:

```bash
GREENCELL_CSV=path/to/data.csv streamlit run app.py
```

PowerShell: `$env:GREENCELL_CSV="path\to\data.csv"; streamlit run app.py`

Required columns: `time, cell, load`. At least 28 days of data, starting on a Monday. The sidebar download gives you a template.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `engine.py` | Data, forecasting, optimizer, guardrail, energy model, profiles |
| `business.py` | Fleet scaling, pricing, 5-year cash flow, scenarios |
| `security.py` | Trust score, classifier, mitigation, scenarios, audit log |
| `analysis.py` | Data-analysis helpers |
| `datasets/` | Synthetic test datasets (see `datasets/README.md`) |
| `DEMO_GUIDE.md` | Demo script and likely questions |

## Limitations

- **Synthetic data** unless you supply a CSV. Power figures, tariff, grid factor, prices and eligibility shares are editable **assumptions**, not measurements.
- **Load-only simulation:** no handover, interference or coverage-hole modelling. A production system must also check coverage KPIs.
- **Neighbours are a grid,** not real network topology. The business case scales a 9-cell cluster and should be validated with a pilot.
- **Security telemetry is simulated.** Users, sources and signalling are generated from load, thresholds are uncalibrated until tuned on real data, and rate limiting is simulated. The classifier is a heuristic, not a proven intrusion detector. Any detection claim applies to simulated scenarios only.
- **"Live" is simulated** (1 tick = 1 hour). In production the same loop would run every 5-15 minutes on live KPIs as an O-RAN rApp on the Non-RT RIC.

## Roadmap

1. Pilot in **advisory mode** on a real operator cluster (recommendations only, no control).
2. Calibrate the forecast and security thresholds on real KPIs.
3. Add coverage and handover KPI checks.
4. Package as an O-RAN rApp for the Non-RT RIC.
