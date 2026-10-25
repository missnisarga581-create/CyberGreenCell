"""Tests for the security layer. Run:  python test_security.py   (or: pytest test_security.py)
All fixtures are deterministic (fixed seeds). Every test drives the REAL classifier, trust engine and optimizer;
nothing here hard-codes a detection result."""
import copy, sys
import numpy as np
from engine import *
import security as S
from security import *

M = train_cached()
P = dict(DEFAULTS)
DAY = M["scen"]["Normal weekday"]
DAYS = sorted(M["test"].day.unique())
BASE = Baseline.from_raw(M["raw"])


def run(sc, enforce=True, day=DAY, cfg=None, p=None):
    return run_security_day(M, day, p or P, sc, enforce, cfg=cfg)


def engine_steps(sc, hours, cfg=None):
    """Drive only the SecurityEngine (no optimizer) over the given hours, in order."""
    pred, actual = get_day(M, DAY)
    eng = SecurityEngine(BASE, cfg, weekend=False)
    out = {}
    for h in range(max(hours) + 1):
        a, atk = sc.true_load(h, actual[h])
        out[h] = eng.step(h, sc.telemetry(h, a, atk), sc.forecast(h, pred[h]), h in sc.event)
    return out


# ---------------------------------------------------------------- 1
def test_01_normal_traffic_no_false_alarm():
    flags, deltas = 0, []
    for d in DAYS:
        r = run(Scenario(), day=d)
        flags += r.summary["attack_hours"] + r.summary["crowd_hours"] + r.summary["untrusted_cell_hours"] + r.summary["blocked_cell_hours"]
        pr, ac = get_day(M, d)
        legacy = savings(simulate(pr, ac, M["sigma"], P, True), P)["pct"]
        deltas.append(abs(r.summary["pct_saved"] - legacy))
    assert flags == 0, f"{flags} false flags across {len(DAYS)} clean days"
    assert max(deltas) < 0.5, f"security layer changed clean-day savings by {max(deltas):.2f} pts"


# ---------------------------------------------------------------- 2
def test_02_coordinated_rise_is_crowd_surge():
    for event in (True, False):                      # with and without a calendar event
        s = engine_steps(scenario_crowd(hour=20, centre=4, pts=40, event=event), [20])[20]
        assert s.cls.label == CROWD, (event, s.cls.label, s.cls.reasons)
        assert 4 in s.cls.cells and len(s.cls.cells) >= 5, s.cls.cells
        assert not any(l == ATTACK for l in s.cls.cell_label.values())


# ---------------------------------------------------------------- 3
def test_03_two_cell_flood_is_attack():
    steps = engine_steps(scenario_battery_drain(), [4])
    for h in (1, 2, 3, 4):
        c = steps[h].cls
        assert c.label == ATTACK and set(c.cells) == {3, 4}, (h, c.label, c.cells)
        assert c.risk >= SEC["attack_thr"] and len(c.reasons) >= 4 and "Rate-limit" in c.mitigation
    assert all(l == NORMAL for c, l in steps[2].cls.cell_label.items() if c not in (3, 4)), "unaffected cells must stay NORMAL"


# ---------------------------------------------------------------- 4
def test_04_false_low_reading_lowers_trust():
    bad = engine_steps(scenario_forced_sleep(), [20])[20].trust[4]
    ok = engine_steps(Scenario(), [20])[20].trust[4]
    assert ok.score >= SEC["trust_ok"] and ok.status == "TRUSTED", ok
    assert bad.score < SEC["trust_susp"] and bad.status == "UNTRUSTED", bad
    failed = {k for k, _ in bad.failed}
    assert {"cross_metric", "neighbour", "history"} <= failed, failed
    assert 0 <= bad.score <= 100


# ---------------------------------------------------------------- 5
def test_05_untrusted_telemetry_blocks_sleep():
    sc = scenario_forced_sleep()
    guarded, naive = run(sc, True), run(scenario_forced_sleep(), False)
    g = guarded.sim[(guarded.sim.cell == 4) & guarded.sim.hour.isin((19, 20, 21))]
    assert (g.state != SLEEP).all() and g.sleep_blocked.all() and (g.proposed != SLEEP).all()
    assert guarded.summary["unsafe_sleep_proposals"] == 0
    assert naive.summary["unsafe_sleep_proposals"] >= 3, "without the gate the poisoned forecast WOULD put the busy cell to sleep"
    assert any("TELEMETRY UNTRUSTED" == t for t in guarded.alerts.title)


# ---------------------------------------------------------------- 6
def test_06_legitimate_high_load_cell_never_sleeps():
    for d in DAYS:
        r = run(Scenario(), day=d).sim
        assert not ((r.state == SLEEP) & (r.actual >= P["t_high"])).any()
    r = run(scenario_crowd(hour=20, centre=4, pts=40)).sim
    assert not ((r.state == SLEEP) & (r.actual >= P["t_high"])).any()
    st, _, _ = decide(np.array([80.0] + [10.0] * 8), P, None)       # unit check on the optimizer itself
    assert st[0] != SLEEP


# ---------------------------------------------------------------- 7
def test_07_attack_on_one_cell_does_not_disable_others():
    clean = run(Scenario())
    atk = run(scenario_battery_drain(cells=(4,)))
    s = atk.sim[atk.sim.hour.isin((1, 2, 3, 4))]
    assert set(s[s.sleep_blocked].cell) == {4}, "only the attacked cell may be blocked"
    assert not s[s.cell != 4].mitigated.any(), "no mitigation outside the attacked cell"
    unaffected = lambda r: int(((r.sim.state == SLEEP) & (r.sim.cell != 4)).sum())
    assert unaffected(atk) >= unaffected(clean) - 6, (unaffected(atk), unaffected(clean))   # optimization continues elsewhere


# ---------------------------------------------------------------- 8
def test_08_missing_or_stale_telemetry_falls_back_safely():
    for kind in ("missing", "stale", "invalid"):
        r = run(scenario_telemetry_fault(hours=(10, 11), cell=4, kind=kind))
        x = r.sim[(r.sim.cell == 4) & r.sim.hour.isin((10, 11))]
        assert (x.trust_status == "UNVERIFIED").all() and (x.trust == SEC["unverified_trust"]).all(), kind
        assert x.sleep_blocked.all() and (x.state != SLEEP).all(), kind
        assert ATTACK not in set(r.sim.sec_label), "missing data must not be called an attack"
        assert set(r.alerts[r.alerts.title == "TELEMETRY UNVERIFIED"].level) == {"INFO"}, kind


# ---------------------------------------------------------------- 9
def test_09_rate_limit_targets_suspicious_traffic_only():
    r = run(scenario_battery_drain())
    s = r.sim[r.sim.hour.isin((1, 2, 3, 4))]
    m = s[s.mitigated]
    assert set(m.cell) == {3, 4} and (m.eff < m.actual).all()
    assert (m.eff / m.actual > 0.05).all(), "rate limiting must never zero a cell's traffic"
    assert r.summary["legit_traffic_retained"] >= 0.9, r.summary["legit_traffic_retained"]
    assert not s[~s.cell.isin([3, 4])].mitigated.any()
    off = run(scenario_battery_drain(), cfg=dict(mitigation=False)).sim
    assert not off.mitigated.any(), "mitigation must be configurable"


# ---------------------------------------------------------------- 10
def test_10_attack_mode_exercises_real_engines():
    calls = {"trust": 0, "classify": 0}
    t0, c0 = SecurityEngine.trust, SecurityEngine.classify
    def t(self, *a, **k): calls["trust"] += 1; return t0(self, *a, **k)
    def c(self, *a, **k): calls["classify"] += 1; return c0(self, *a, **k)
    SecurityEngine.trust, SecurityEngine.classify = t, c
    try:
        base = run(scenario_attack_mode())
    finally:
        SecurityEngine.trust, SecurityEngine.classify = t0, c0
    assert calls == {"trust": 24, "classify": 24}, calls
    assert base.summary["attack_hours"] == 4 and base.summary["untrusted_cell_hours"] == 3
    assert base.summary["unsafe_sleep_proposals"] == 0 and base.summary["unsafe_sleep_hours"] == 0
    # not hard-coded: changing thresholds changes the outcome
    assert run(scenario_attack_mode(), cfg=dict(attack_thr=101)).summary["attack_hours"] == 0
    assert run(scenario_attack_mode(), cfg=dict(cons_gap=500, nb_gap=500, hist_z=500, drop_pts=500, fc_k=500)).summary["untrusted_cell_hours"] == 0
    # optimizer consumes the result: enforcing vs not changes decisions
    assert run(scenario_attack_mode(), False).summary["unsafe_sleep_proposals"] > base.summary["unsafe_sleep_proposals"]
    # reproducible
    again = run(scenario_attack_mode())
    assert again.summary == base.summary and again.audit.entries == base.audit.entries
    assert all(0 <= x.score <= 100 for s in base.steps for x in s.trust)


# ---------------------------------------------------------------- 11
def test_11_audit_log_detects_tampering():
    log = run(scenario_attack_mode()).audit
    assert len(log.entries) > 10 and log.verify()["ok"]
    assert all(set(("ts", "cell", "trust", "classification", "decision", "explanation", "prev_hash", "hash")) <= set(e) for e in log.entries)
    for mutate in (lambda L: L.entries[5].__setitem__("trust", L.entries[5]["trust"] + 1.0),
                   lambda L: L.entries[7].__setitem__("decision", L.entries[7]["decision"] + "_EDITED"),
                   lambda L: L.entries.pop(3),
                   lambda L: L.entries.reverse()):
        t = copy.deepcopy(log); mutate(t)
        v = t.verify()
        assert not v["ok"] and v["first_bad"] is not None, v
    assert AuditLog.from_jsonl(log.to_jsonl()).verify()["ok"]          # export/import round trip stays valid


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    fails = 0
    for t in TESTS:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(TESTS) - fails}/{len(TESTS)} security tests passed")
    sys.exit(1 if fails else 0)
