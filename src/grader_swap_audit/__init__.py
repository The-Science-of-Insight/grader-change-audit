"""grader_swap_audit 0.1.0: audit a grader change on stored agent runs.

When a benchmark replaces its grader (a scorer file, a checker, a test suite) and judges the stored runs again,
every run has two verdicts, old and new. This tool:

  flip_report(old, new)               counts verdicts that moved each way, the net change and an exact McNemar
                                      test of the net change; per agent if you pass agent labels.
  plan_audit(old, new, budget, ...)   picks runs for a human to label: mode "compare" draws flipped runs at
                                      random; mode "pass_rate" draws a stratified sample over the four verdict
                                      cells (fail-fail, fail-to-pass, pass-to-fail, pass-pass).
  compare_graders(old, new, idx, human)    which grader is more accurate, from labelled flipped runs.
  estimate_pass_rate(old, new, idx, human) the true pass rate from a stratified audit.
  order_agents({agent: (estimate, se)})    which pairs of agents are ordered beyond noise.

Command line (CSV with columns old,new and optionally human (blank when not labelled) and agent):
  python grader_swap_audit.py report runs.csv
  python grader_swap_audit.py plan runs.csv --budget 100 --mode pass_rate --seed 1
Exit code 2 on invalid input.

When to trust it. In the simulation study that ships with this file (2,000 runs per evaluation, binary verdicts,
true pass rates of 20% to 56% in the audit rounds 2 to 4, perfect human labels drawn at random as planned), the
accuracy comparison from 20 or more audited flips covered the realised accuracy difference in at least 95% of
evaluations and named the wrong grader in at most about 1%; the stratified pass-rate interval covered at least 95.9% and was 29% to 71% of the
width of a simple random audit of the same size, but over-covered in many settings, so its width is conservative;
per-agent stratified audits of 50 or 100 runs almost never ordered two agents the wrong way.

When not to trust it. The flip comparison answers only "which grader is more accurate on these runs"; it says
nothing about errors both graders share, which can be large. Never treat agreed verdicts as correct: in the study,
an audit of flipped runs alone covered the true pass rate in as little as 0% of evaluations. It assumes human labels
are the truth, audited runs are drawn at random as planned (within each cell), runs are independent, and the
stored runs are the population you care about (no agent was rerun). Not validated for labels chosen by hand, for
graders that return scores rather than pass or fail, for very small cells, or for repeated runs of the same task.
"""
import csv
import math
import sys

import numpy as np

__version__ = "0.1.0"
Z = 1.959963984540054
CELLS = ("fail_fail", "fail_to_pass", "pass_to_fail", "pass_pass")
GUESS = np.array([0.05, 0.5, 0.5, 0.05])


# ---------- input checks ----------
def _verdicts(x, name):
    try:
        a = np.asarray(x)
    except Exception as e:  # pragma: no cover
        raise ValueError(f"{name}: cannot read as an array ({e})")
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence of 0/1 verdicts")
    if a.dtype == bool:
        return a.astype(int)
    try:
        f = a.astype(float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain only 0 and 1")
    if not np.all(np.isin(f, (0.0, 1.0))):
        raise ValueError(f"{name} must contain only 0 and 1")
    return f.astype(int)


def _pair(old, new):
    o, n = _verdicts(old, "old"), _verdicts(new, "new")
    if o.size != n.size:
        raise ValueError(f"old and new have different lengths ({o.size} and {n.size})")
    return o, n


def _labels(idx, human, n):
    try:
        i = np.asarray(idx)
        if i.ndim != 1 or i.size == 0:
            raise ValueError
        if i.dtype.kind == "f" and not np.all(i == np.floor(i)):
            raise ValueError
        i = i.astype(int)
    except (TypeError, ValueError):
        raise ValueError("audited indices must be a non-empty 1D sequence of whole numbers")
    if np.any(i < 0) or np.any(i >= n):
        raise ValueError(f"audited indices must lie in 0..{n - 1}")
    if np.unique(i).size != i.size:
        raise ValueError("audited indices must not repeat")
    h = _verdicts(human, "human")
    if h.size != i.size:
        raise ValueError("human labels and audited indices have different lengths")
    return i, h


def cells(old, new):
    """Cell code per run: 0 fail-fail, 1 fail-to-pass, 2 pass-to-fail, 3 pass-pass."""
    o, n = _pair(old, new)
    return 2 * o + n


# ---------- reports ----------
def mcnemar_exact_p(f2p, p2f):
    """Two-sided exact McNemar p value for the net change, from the two flip counts."""
    for v in (f2p, p2f):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError("flip counts must be non-negative whole numbers")
    n = int(f2p + p2f)
    if n == 0:
        return 1.0
    k = int(min(f2p, p2f))
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    return min(1.0, 2 * math.exp(m) * sum(math.exp(v - m) for v in logs))


def _report(o, n):
    N = o.size
    f2p = int(np.sum((o == 0) & (n == 1)))
    p2f = int(np.sum((o == 1) & (n == 0)))
    return {"runs": N, "pass_pass": int(np.sum((o == 1) & (n == 1))), "fail_fail": int(np.sum((o == 0) & (n == 0))),
            "fail_to_pass": f2p, "pass_to_fail": p2f, "flips": f2p + p2f, "flip_share": (f2p + p2f) / N,
            "net": f2p - p2f, "net_share": (f2p - p2f) / N, "old_pass_rate": float(o.mean()),
            "new_pass_rate": float(n.mean()), "mcnemar_p": mcnemar_exact_p(f2p, p2f)}


def flip_report(old, new, agent=None):
    """Flips each way, net change and McNemar p; with agent labels, also one report per agent.
    The net change says nothing about which grader is more accurate: report the flips each way."""
    o, n = _pair(old, new)
    out = _report(o, n)
    if agent is not None:
        a = np.asarray(agent).astype(str)
        if a.shape != o.shape:
            raise ValueError("agent must have one label per run")
        out["by_agent"] = {k: _report(o[a == k], n[a == k]) for k in sorted(set(a.tolist()))}
    return out


# ---------- planning ----------
def allocate(sizes, m, guess=GUESS, min_per=2):
    """Labels per verdict cell: proportional to size x sqrt(g(1-g)), at least min_per per non-empty cell, never
    more than the cell holds (the total can differ from m by rounding)."""
    sizes = np.asarray(sizes, int)
    w = sizes * np.sqrt(guess * (1 - guess))
    n = np.zeros(4, int) if w.sum() == 0 else np.floor(m * w / w.sum() + 0.5).astype(int)
    n = np.maximum(n, np.minimum(min_per, sizes))
    return np.minimum(n, sizes)


def plan_audit(old, new, budget, mode="pass_rate", seed=None, guess=(0.05, 0.5, 0.5, 0.05)):
    """Runs to give a human, as sorted row indices. mode "compare": up to `budget` flipped runs at random (for
    compare_graders). mode "pass_rate": a stratified sample over the four verdict cells (for estimate_pass_rate);
    `guess` is your prior guess of the error rate in each cell and only moves the allocation."""
    o, n = _pair(old, new)
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)) or budget < 1:
        raise ValueError("budget must be a positive whole number")
    if mode not in ("compare", "pass_rate"):
        raise ValueError('mode must be "compare" or "pass_rate"')
    g = np.asarray(guess, float)
    if g.shape != (4,) or np.any(~np.isfinite(g)) or np.any(g <= 0) or np.any(g >= 1):
        raise ValueError("guess must be four error rates strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    h = 2 * o + n
    if mode == "compare":
        flips = np.flatnonzero((h == 1) | (h == 2))
        pick = rng.permutation(flips)[:budget]
        return {"mode": mode, "runs": sorted(int(i) for i in pick), "flips": int(flips.size)}
    sizes = np.bincount(h, minlength=4)
    nl = allocate(sizes, budget, g)
    perm = rng.permutation(o.size)
    pick = np.concatenate([perm[h[perm] == c][:nl[c]] for c in range(4)])
    return {"mode": mode, "runs": sorted(int(i) for i in pick),
            "labels_per_cell": dict(zip(CELLS, (int(v) for v in nl))), "cell_sizes": dict(zip(CELLS, (int(v) for v in sizes)))}


# ---------- estimates ----------
def wilson(x, n, z=Z):
    if n <= 0:
        return 0.0, 1.0
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def compare_graders(old, new, idx, human):
    """Accuracy of the new grader minus the old one on these runs, from human labels on flipped runs drawn at
    random. Only flipped runs can differ, so labels on agreed runs are ignored. Returns the estimate, a 95%
    interval (Wilson on the share of flips the new grader got right, scaled by the flip share), a verdict and
    warnings."""
    o, n = _pair(old, new)
    i, hl = _labels(idx, human, o.size)
    flip = o[i] != n[i]
    D = int(np.sum(o != n))
    if D == 0:
        return {"flips": 0, "estimate": 0.0, "lo": 0.0, "hi": 0.0, "audited_flips": 0,
                "verdict": "no flips: the graders agree on every run", "warnings": []}
    k = int(flip.sum())
    if k == 0:
        raise ValueError("no audited run is a flipped run; label flipped runs (plan_audit mode 'compare')")
    x = int(np.sum(n[i][flip] == hl[flip]))
    lo, hi = wilson(x, k)
    f = D / o.size
    est = f * (2 * x / k - 1)
    lo, hi = f * (2 * lo - 1), f * (2 * hi - 1)
    verdict = ("new grader more accurate" if lo > 0 else "old grader more accurate" if hi < 0
               else "no clear difference")
    w = []
    if k < 20:
        w.append(f"only {k} flipped runs audited; at 10 the interval was valid in our simulation but rarely decisive")
    w.append("this compares the graders only; errors both graders share are invisible here")
    return {"flips": D, "audited_flips": k, "new_right_share": x / k, "estimate": est, "lo": lo, "hi": hi,
            "verdict": verdict, "warnings": w}


def stratified_estimate(sizes, n_lab, x_pass):
    """Pass rate from labels per verdict cell: estimate, 95% Wald interval with smoothed cell variances (x+1)/(n+2)
    and finite population correction, and standard error."""
    sizes = np.asarray(sizes, float)
    n_lab = np.asarray(n_lab, float)
    x_pass = np.asarray(x_pass, float)
    N = sizes.sum()
    W = sizes / N
    p = np.where(n_lab > 0, x_pass / np.maximum(n_lab, 1), 0.0)
    pt = (x_pass + 1) / (n_lab + 2)
    fpc = np.where(sizes > 1, (sizes - n_lab) / np.maximum(sizes - 1, 1), 0.0)
    var = np.sum(np.where(n_lab > 0, W * W * pt * (1 - pt) / np.maximum(n_lab, 1) * fpc, 0.0))
    est = float(np.sum(W * p))
    se = math.sqrt(var)
    return est, max(0.0, est - Z * se), min(1.0, est + Z * se), se


def estimate_pass_rate(old, new, idx, human):
    """True pass rate of these runs from a stratified audit (labels drawn at random within each verdict cell,
    as plan_audit mode 'pass_rate' does). Every non-empty cell needs at least one label."""
    o, n = _pair(old, new)
    i, hl = _labels(idx, human, o.size)
    h = 2 * o + n
    sizes = np.bincount(h, minlength=4)
    nl = np.bincount(h[i], minlength=4)
    x = np.bincount(h[i], weights=hl, minlength=4)
    empty = [CELLS[c] for c in range(4) if sizes[c] > 0 and nl[c] == 0]
    if empty:
        raise ValueError(f"no labels in non-empty cells {empty}; never assume agreed verdicts are correct")
    est, lo, hi, se = stratified_estimate(sizes, nl, x)
    w = []
    small = [CELLS[c] for c in range(4) if 0 < nl[c] < 10 and sizes[c] >= 10]
    if small:
        w.append(f"fewer than 10 labels in {small}; the interval leans on smoothing there")
    cell_err = {}
    for c in range(4):
        if nl[c]:
            oc, nc = c // 2, c % 2
            cell_err[CELLS[c]] = {"labelled": int(nl[c]), "true_pass_share": float(x[c] / nl[c]),
                                  "old_right_share": float(np.mean(hl[h[i] == c] == oc)),
                                  "new_right_share": float(np.mean(hl[h[i] == c] == nc))}
    return {"estimate": est, "lo": lo, "hi": hi, "se": se, "old_pass_rate": float(o.mean()),
            "new_pass_rate": float(n.mean()), "cells": cell_err, "warnings": w}


def order_agents(estimates):
    """Pairs of agents ordered beyond noise: {agent: (estimate, se)} from estimate_pass_rate run per agent on
    separate runs. Returns one row per pair with the difference, its 95% interval and the call."""
    if not isinstance(estimates, dict) or len(estimates) < 2:
        raise ValueError("estimates must be a dict of at least two agents")
    for k, v in estimates.items():
        if (not isinstance(v, (tuple, list)) or len(v) != 2 or not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in v)
                or not all(math.isfinite(t) for t in v) or v[1] < 0):
            raise ValueError(f"estimates[{k!r}] must be (estimate, non-negative se)")
    names = sorted(estimates)
    rows = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ea, sa = estimates[names[a]]
            eb, sb = estimates[names[b]]
            d = eb - ea
            se = math.hypot(sa, sb)
            lo, hi = d - Z * se, d + Z * se
            call = (f"{names[b]} ahead" if lo > 0 else f"{names[a]} ahead" if hi < 0 else "not separated")
            rows.append({"a": names[a], "b": names[b], "diff_b_minus_a": d, "lo": lo, "hi": hi, "call": call})
    return rows


# ---------- command line ----------
def _read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"old", "new"} <= set(rows[0]):
        raise ValueError("the CSV needs a header with columns old and new (optional: human, agent)")
    old, new, idx, hum, ag = [], [], [], [], []
    for r, row in enumerate(rows, start=2):
        try:
            o, n = int(row["old"]), int(row["new"])
        except (TypeError, ValueError):
            raise ValueError(f"line {r}: old and new must be 0 or 1")
        old.append(o); new.append(n)
        hv = (row.get("human") or "").strip()
        if hv:
            try:
                hum.append(int(hv)); idx.append(len(old) - 1)
            except ValueError:
                raise ValueError(f"line {r}: human must be 0, 1 or blank")
        ag.append(row.get("agent"))
    return old, new, idx, hum, (ag if all(a is not None for a in ag) and "agent" in rows[0] else None)


def main(argv=None):
    import argparse
    import json
    p = argparse.ArgumentParser(description="Audit a grader change on stored agent runs.")
    p.add_argument("command", choices=["report", "plan"])
    p.add_argument("csv")
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--mode", default="pass_rate", choices=["pass_rate", "compare"])
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args(argv)
    try:
        old, new, idx, hum, agent = _read_csv(a.csv)
        if a.command == "plan":
            out = plan_audit(old, new, a.budget, mode=a.mode, seed=a.seed)
        else:
            out = {"flips": flip_report(old, new, agent)}
            if idx:
                o, n = np.array(old), np.array(new)
                i = np.array(idx)
                if np.any(o[i] != n[i]):
                    out["compare"] = compare_graders(old, new, idx, hum)
                try:
                    out["pass_rate"] = estimate_pass_rate(old, new, idx, hum)
                except ValueError as e:
                    out["pass_rate"] = {"error": str(e)}
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
