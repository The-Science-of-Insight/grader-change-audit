"""Tests for grader_swap_audit: reproduce the case study's numbers and check bad input.
Run: python3 -m pytest -q -p no:cacheprovider test_grader_swap_audit.py"""
from conftest import load_study
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
import grader_change_audit as gsa  # noqa: E402

spec = importlib.util.spec_from_file_location("investigate_cs", HERE / "investigate.py")
inv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inv)
RESULTS = json.loads((HERE / "results.json").read_text())


def test_full_run_reproduces_results_json():
    """Every round, rerun at scale 1 with the recorded seed, gives exactly the numbers in results.json."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        out = inv.main([])
    assert out["seed"] == RESULTS["seed"]
    assert out["code_sha256"] == RESULTS["code_sha256"]
    assert out["results"] == RESULTS["results"]


def test_paper_counts_through_tool():
    """The audited benchmark's scorer swap: 482 fail-to-pass and 412 pass-to-fail flips."""
    old = np.array([0] * 482 + [1] * 412 + [1] * 100 + [0] * 100)
    new = np.array([1] * 482 + [0] * 412 + [1] * 100 + [0] * 100)
    rep = gsa.flip_report(old, new)
    ex = RESULTS["results"]["R1"]["paper_example"]
    assert rep["fail_to_pass"] == ex["f2p"] and rep["pass_to_fail"] == ex["p2f"]
    assert rep["flips"] == ex["flips"] and rep["net"] == ex["net"]
    assert round(rep["mcnemar_p"], 6) == ex["mcnemar_p"]


def test_allocation_and_stratified_estimator_match_investigation():
    rng = np.random.default_rng(7)
    for _ in range(300):
        sizes = rng.integers(0, 400, 4)
        if sizes.sum() == 0:
            continue
        m = int(rng.integers(5, 250))
        a = gsa.allocate(sizes, m)
        assert np.array_equal(a, inv.allocate(sizes, m))
        x = np.array([rng.integers(0, a[c] + 1) for c in range(4)])
        assert gsa.stratified_estimate(sizes, a, x) == inv.stratified_estimate(sizes, a, x)


def test_round3_evaluation_through_tool():
    """One round 3 evaluation: plan_audit draws the same runs as the investigation, and estimate_pass_rate gives
    the same estimate and interval."""
    for seed, m in [(11, 50), (12, 100), (13, 200)]:
        sim = np.random.default_rng(seed + 1000)
        y, g0, g1 = inv.simulate(sim, 2000, 0.5, **dict(inv.PAIRS["tighten"], s0=0.03, s1=0.03))
        ref = inv.audit_designs(np.random.default_rng(seed), y, g0, g1, m)["stratified"]
        plan = gsa.plan_audit(g0.astype(int), g1.astype(int), m, mode="pass_rate", seed=seed)
        idx = np.array(plan["runs"])
        got = gsa.estimate_pass_rate(g0.astype(int), g1.astype(int), idx, y[idx].astype(int))
        assert len(idx) == ref[3]
        assert (got["estimate"], got["lo"], got["hi"]) == pytest.approx(ref[:3], abs=1e-12)


def test_round2_interval_through_tool():
    """compare_graders gives the investigation's flip-audit interval."""
    sim = np.random.default_rng(99)
    y, g0, g1 = inv.simulate(sim, 2000, 0.5, **inv.PAIRS["mild_better"])
    plan = gsa.plan_audit(g0, g1, 50, mode="compare", seed=3)
    idx = np.array(plan["runs"])
    got = gsa.compare_graders(g0, g1, idx, y[idx].astype(int))
    D = int(np.sum(g0 != g1))
    x = int(np.sum(g1[idx] == y[idx]))
    est, lo, hi = inv.flip_audit_interval(D, 2000, x, len(idx))
    assert (got["estimate"], got["lo"], got["hi"]) == pytest.approx((float(est), float(lo), float(hi)), abs=1e-12)


def test_key_findings_in_results():
    r = RESULTS["results"]
    assert r["R2"]["min_cov_k20plus"] >= 0.95 and r["R2"]["max_wrong_k20plus"] <= 0.025
    assert r["R3"]["min_cov"]["flips_only"] < 0.5 <= r["R3"]["min_cov"]["stratified"]
    assert r["R4"]["max_wrong"] <= 0.025


def test_order_agents():
    rows = gsa.order_agents({"a": (0.40, 0.01), "b": (0.50, 0.01), "c": (0.41, 0.02)})
    calls = {(x["a"], x["b"]): x["call"] for x in rows}
    assert calls[("a", "b")] == "b ahead" and calls[("a", "c")] == "not separated"


def test_no_flips_and_warnings():
    v = [0, 1, 1, 0]
    assert gsa.compare_graders(v, v, [0], [0])["flips"] == 0
    r = gsa.compare_graders([0, 1, 0, 1], [1, 0, 0, 1], [0, 1], [1, 0])
    assert r["verdict"] in ("new grader more accurate", "no clear difference") and r["warnings"]


@pytest.mark.parametrize("old,new", [([], []), ([0, 2], [0, 1]), ([0, 1], [0]), ([[0, 1]], [[0, 1]]),
                                     (["a", "b"], [0, 1]), ([0, float("nan")], [0, 1])])
def test_bad_verdicts(old, new):
    with pytest.raises(ValueError):
        gsa.flip_report(old, new)


def test_bad_audits():
    old, new = [0, 0, 1, 1, 0, 1], [0, 1, 1, 0, 0, 1]
    with pytest.raises(ValueError):
        gsa.compare_graders(old, new, [0, 0], [0, 0])          # repeated index
    with pytest.raises(ValueError):
        gsa.compare_graders(old, new, [9], [0])                # out of range
    with pytest.raises(ValueError):
        gsa.compare_graders(old, new, [0, 2], [0, 1])          # no flipped run labelled
    with pytest.raises(ValueError):
        gsa.compare_graders(old, new, [1.5], [1])              # not a whole number
    with pytest.raises(ValueError):
        gsa.compare_graders(old, new, [1, 3], [1])             # length mismatch
    with pytest.raises(ValueError):
        gsa.estimate_pass_rate(old, new, [1, 3], [1, 0])       # agreed cells unlabelled
    with pytest.raises(ValueError):
        gsa.plan_audit(old, new, 0)
    with pytest.raises(ValueError):
        gsa.plan_audit(old, new, 5, mode="all")
    with pytest.raises(ValueError):
        gsa.plan_audit(old, new, 5, guess=(0, 0.5, 0.5, 0.05))
    with pytest.raises(ValueError):
        gsa.order_agents({"a": (0.5, 0.1)})
    with pytest.raises(ValueError):
        gsa.order_agents({"a": (0.5, -0.1), "b": (0.4, 0.1)})
    with pytest.raises(ValueError):
        gsa.mcnemar_exact_p(-1, 3)


def test_cli(tmp_path):
    good = tmp_path / "runs.csv"
    good.write_text("old,new,human,agent\n0,1,1,x\n1,0,1,x\n1,1,1,y\n0,0,0,y\n1,1,,x\n0,1,0,y\n")
    r = subprocess.run([sys.executable, gsa.__file__, "report", str(good)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout)["flips"]["flips"] == 3
    r = subprocess.run([sys.executable, gsa.__file__, "plan", str(good), "--budget", "3",
                        "--seed", "1"], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout)["runs"]
    bad = tmp_path / "bad.csv"
    bad.write_text("old,new\n0,yes\n")
    r = subprocess.run([sys.executable, gsa.__file__, "report", str(bad)],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "line 2" in r.stderr


def test_booleans_refused():
    """Booleans are not estimates, budgets or flip counts (added after independent review 1)."""
    with pytest.raises(ValueError):
        gsa.order_agents({"a": (True, 0.1), "b": (0.4, 0.1)})
    with pytest.raises(ValueError):
        gsa.order_agents({"a": (0.5, False), "b": (0.4, 0.1)})
    with pytest.raises(ValueError):
        gsa.plan_audit([0, 0, 1, 1], [0, 1, 1, 0], True)
    with pytest.raises(ValueError):
        gsa.mcnemar_exact_p(True, 3)


def test_targeted_fixes_track_accuracy():
    """Round 1: with fixes that only cut false passes, the net change and the accuracy change move together,
    unlike the symmetric random draw (added after independent review 1)."""
    r1 = RESULTS["results"]["R1"]
    assert r1["targeted"]["corr_net_dacc"] < -0.8 < r1["corr_net_dacc"]
