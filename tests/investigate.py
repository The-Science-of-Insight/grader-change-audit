"""Case study: auditing a grader change in an agent benchmark (Agentic Evals, 2026-12-17).

When a benchmark team replaces its grader and judges stored runs again, each run gets two verdicts, old and new.
This file simulates such changes and asks what the two verdicts plus a small human audit can tell a team.

Simulation model (one agent's runs, or several agents' runs judged by the same two graders):
  each run truly passes (y = 1) with probability theta;
  a wrong run (y = 0) is a shared false pass with probability s0 (both graders pass it), otherwise each grader g
  passes it independently with probability fp_g;
  a right run (y = 1) is a shared false fail with probability s1 (both graders fail it), otherwise each grader g
  fails it independently with probability fn_g.
Human audit labels are the truth. Every number comes from one run at SEED, one random stream per round.

Usage: python investigate.py [R1 R2 ...] [--scale s]
Prints {"seed", "scale", "code_sha256", "results": {R1: ...}}.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SEED = 20261217
Z = 1.959963984540054


# ---------- shared pieces ----------
def simulate(rng, n, theta, fp0, fn0, fp1, fn1, s0=0.0, s1=0.0, reps=None):
    """Truth and the two graders' verdicts; arrays of shape (reps, n) or (n,)."""
    shape = (n,) if reps is None else (reps, n)
    y = rng.random(shape) < theta
    u = rng.random(shape)
    shared_fp = (~y) & (u < s0)
    shared_fn = y & (u < s1)
    a = rng.random(shape)
    b = rng.random(shape)
    g0 = np.where(y, a >= fn0, a < fp0)
    g1 = np.where(y, b >= fn1, b < fp1)
    g0 = np.where(shared_fp, True, np.where(shared_fn, False, g0))
    g1 = np.where(shared_fp, True, np.where(shared_fn, False, g1))
    return y, g0, g1


def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar p value for b fail-to-pass and c pass-to-fail flips."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(v - m) for v in logs)
    return min(1.0, 2 * tail)


def wilson(x, n, z=Z):
    x = np.asarray(x, float)
    n = np.asarray(n, float)
    nn = np.maximum(n, 1)
    p = x / nn
    den = 1 + z * z / nn
    c = (p + z * z / (2 * nn)) / den
    h = z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / den
    return np.where(n > 0, c - h, 0.0), np.where(n > 0, c + h, 1.0)


def r3(x):
    return float(round(float(x), 6))


# ---------- R1 ----------
def round1(rng, scale):
    """Does the net change track flips and the accuracy change?"""
    S = max(200, int(2000 * scale))
    n = 2000
    rows = []
    for _ in range(S):
        theta = rng.uniform(0.2, 0.8)
        fp0, fn0, fp1, fn1 = rng.uniform(0, 0.2, 4)
        s0, s1 = rng.uniform(0, 0.1, 2)
        y, g0, g1 = simulate(rng, n, theta, fp0, fn0, fp1, fn1, s0, s1)
        f2p = int(np.sum(~g0 & g1))
        p2f = int(np.sum(g0 & ~g1))
        net = (f2p - p2f) / n
        dacc = (np.sum(g1 == y) - np.sum(g0 == y)) / n
        rows.append((f2p, p2f, net, dacc))
    a = np.array(rows, float)
    flips = a[:, 0] + a[:, 1]
    net, dacc = a[:, 2], a[:, 3]
    small = np.abs(net) < 0.01
    ratio = flips / np.maximum(np.abs(a[:, 0] - a[:, 1]), 1)
    out = {
        "scenarios": S, "n_runs": n,
        "median_flip_share": r3(np.median(flips / n)),
        "median_flips_per_net": r3(np.median(ratio)),
        "corr_net_dacc": r3(np.corrcoef(net, dacc)[0, 1]),
        "corr_absnet_absdacc": r3(np.corrcoef(np.abs(net), np.abs(dacc))[0, 1]),
        "share_small_net": r3(np.mean(small)),
        "share_small_net_big_dacc": r3(np.mean(small & (np.abs(dacc) >= 0.02))),
        "share_big_dacc_given_small_net": r3(np.mean(np.abs(dacc[small]) >= 0.02)) if small.any() else 0.0,
        "share_sign_disagree": r3(np.mean(np.sign(net) != np.sign(dacc))),
        "max_absdacc_small_net": r3(np.max(np.abs(dacc[small]))) if small.any() else 0.0,
    }
    named = {
        # the new grader closes a loose check: fewer false passes, same false fails
        "tighten": dict(theta=0.5, fp0=0.15, fn0=0.03, fp1=0.02, fn1=0.03),
        # both error rates fall by the same amount: little net change, accuracy up
        "balanced_fix": dict(theta=0.5, fp0=0.10, fn0=0.10, fp1=0.02, fn1=0.02),
        # a false-pass fix traded for new false fails: net falls, accuracy unchanged
        "trade": dict(theta=0.5, fp0=0.12, fn0=0.02, fp1=0.02, fn1=0.12),
    }
    out["named"] = {}
    for k, p in named.items():
        y, g0, g1 = simulate(rng, 20000, **p)
        f2p = int(np.sum(~g0 & g1)); p2f = int(np.sum(g0 & ~g1))
        out["named"][k] = {"n": 20000, "f2p": f2p, "p2f": p2f, "flip_share": r3((f2p + p2f) / 20000),
                           "net": r3((f2p - p2f) / 20000),
                           "dacc": r3((np.sum(g1 == y) - np.sum(g0 == y)) / 20000)}
    # targeted fixes: the new grader only cuts false passes (false fails and shared errors unchanged), so the
    # change in false passes drives both the net and the accuracy change
    T = []
    for _ in range(S):
        theta = rng.uniform(0.2, 0.8)
        fp0, fn0 = rng.uniform(0, 0.2, 2)
        fp1 = fp0 * rng.uniform(0, 1)
        s0, s1 = rng.uniform(0, 0.1, 2)
        y, g0, g1 = simulate(rng, n, theta, fp0, fn0, fp1, fn0, s0, s1)
        T.append(((np.sum(~g0 & g1) - np.sum(g0 & ~g1)) / n, (np.sum(g1 == y) - np.sum(g0 == y)) / n))
    t = np.array(T, float)
    out["targeted"] = {"scenarios": S, "corr_net_dacc": r3(np.corrcoef(t[:, 0], t[:, 1])[0, 1]),
                       "share_net_down_acc_up": r3(np.mean((t[:, 0] < 0) & (t[:, 1] > 0)))}
    out["paper_example"] = {"f2p": 482, "p2f": 412, "flips": 894, "net": 70,
                            "mcnemar_p": r3(mcnemar_exact_p(482, 412)),
                            "feasible_records": 94080,
                            "flip_share": r3(894 / 94080), "net_share": r3(70 / 94080)}
    return out


PAIRS = {
    "tighten": dict(fp0=0.15, fn0=0.03, fp1=0.02, fn1=0.03),
    "balanced_fix": dict(fp0=0.10, fn0=0.10, fp1=0.02, fn1=0.02),
    "trade": dict(fp0=0.12, fn0=0.02, fp1=0.02, fn1=0.12),
    "mild_better": dict(fp0=0.08, fn0=0.05, fp1=0.04, fn1=0.05),
    "worse": dict(fp0=0.03, fn0=0.05, fp1=0.10, fn1=0.05),
    "shared": dict(fp0=0.15, fn0=0.03, fp1=0.02, fn1=0.03, s0=0.05, s1=0.05),
}


def sample_mask(rng, eligible, k):
    """Per row, a mask of min(k, eligible count) eligible positions drawn without replacement."""
    keys = np.where(eligible, rng.random(eligible.shape), np.inf)
    order = np.argsort(keys, axis=1)
    rank = np.empty_like(order)
    rows = np.arange(eligible.shape[0])[:, None]
    rank[rows, order] = np.arange(eligible.shape[1])[None, :]
    return (rank < k) & eligible


def flip_audit_interval(D, n, x, k):
    """Accuracy difference (new minus old) from x of k audited flips where the new grader was right."""
    lo, hi = wilson(x, k)
    f = D / n
    est = f * (2 * x / np.maximum(k, 1) - 1)
    return est, f * (2 * lo - 1), f * (2 * hi - 1)


def round2(rng, scale):
    """Audit of flipped runs: which grader is more accurate?"""
    reps = max(200, int(2000 * scale))
    n = 2000
    out = {"n_runs": n, "reps": reps, "theta": 0.5, "budgets": [10, 20, 50, 100], "pairs": {}}
    worst_cov = {}
    worst_wrong = {}
    for name, p in PAIRS.items():
        y, g0, g1 = simulate(rng, n, 0.5, reps=reps, **p)
        c0 = g0 == y
        c1 = g1 == y
        flip = g0 != g1
        D = flip.sum(1)
        new_right = flip & c1
        true_d = (c1.sum(1) - c0.sum(1)) / n
        cell = {"mean_flips": r3(D.mean()), "mean_true_dacc": r3(true_d.mean())}
        for k in out["budgets"]:
            m = sample_mask(rng, flip, k)
            kk = m.sum(1)
            x = (m & new_right).sum(1)
            est, lo, hi = flip_audit_interval(D, n, x, kk)
            cov = np.mean((lo <= true_d) & (true_d <= hi))
            right = np.where(true_d > 0, lo > 0, np.where(true_d < 0, hi < 0, False))
            wrong = np.where(true_d > 0, hi < 0, np.where(true_d < 0, lo > 0, False))
            anyd = (lo > 0) | (hi < 0)
            # same number of runs drawn at random from all runs
            mr = sample_mask(rng, np.ones_like(flip), k)
            b = (mr & flip & c1).sum(1) + 0.5
            c = (mr & flip & c0).sum(1) + 0.5
            nn = k + 1.0
            d = (b - c) / nn
            se = np.sqrt(np.maximum((b + c) / nn - d * d, 0) / nn)
            rlo, rhi = d - Z * se, d + Z * se
            rcov = np.mean((rlo <= true_d) & (true_d <= rhi))
            rright = np.where(true_d > 0, rlo > 0, np.where(true_d < 0, rhi < 0, False))
            rwrong = np.where(true_d > 0, rhi < 0, np.where(true_d < 0, rlo > 0, False))
            cell[f"k{k}"] = {
                "flip_audit": {"coverage": r3(cov), "right": r3(np.mean(right)), "wrong": r3(np.mean(wrong)),
                               "any_declared": r3(np.mean(anyd)), "width": r3(np.mean(hi - lo)),
                               "coverage_ci95": [r3(v) for v in wilson(cov * reps, reps)]},
                "random_audit": {"coverage": r3(rcov), "right": r3(np.mean(rright)), "wrong": r3(np.mean(rwrong)),
                                 "any_declared": r3(np.mean((rlo > 0) | (rhi < 0))), "width": r3(np.mean(rhi - rlo))},
            }
            if k >= 20:
                worst_cov[f"{name}_k{k}"] = cov
                worst_wrong[f"{name}_k{k}"] = float(np.mean(wrong))
        out["pairs"][name] = cell
    out["min_cov_k20plus"] = r3(min(worst_cov.values()))
    out["argmin_cov_k20plus"] = min(worst_cov, key=worst_cov.get)
    out["max_wrong_k20plus"] = r3(max(worst_wrong.values()))
    return out


CELL_GUESS = np.array([0.05, 0.5, 0.5, 0.05])  # guessed error rate in cells fail-fail, f->p, p->f, pass-pass


def allocate(sizes, m, guess=CELL_GUESS, min_per=2):
    """Labels per verdict cell: proportional to size x sqrt(g(1-g)), at least min_per per non-empty cell,
    never more than the cell holds. The total can differ from m by rounding."""
    sizes = np.asarray(sizes, int)
    w = sizes * np.sqrt(guess * (1 - guess))
    n = np.zeros(4, int) if w.sum() == 0 else np.floor(m * w / w.sum() + 0.5).astype(int)
    n = np.maximum(n, np.minimum(min_per, sizes))
    return np.minimum(n, sizes)


def stratified_estimate(sizes, n_lab, x_pass):
    """Pass rate from labels in each verdict cell: estimate, Wald interval with smoothed cell variances
    (x+1)/(n+2) and finite population correction. Cells with no labels are not allowed when non-empty."""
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


R3_CELLS = {
    "tighten_s0": ("tighten", 0.5, 0.0), "tighten_s3": ("tighten", 0.5, 0.03), "tighten_s8": ("tighten", 0.5, 0.08),
    "balanced_s0": ("balanced_fix", 0.5, 0.0), "balanced_s3": ("balanced_fix", 0.5, 0.03),
    "balanced_s8": ("balanced_fix", 0.5, 0.08), "tighten_t20_s3": ("tighten", 0.2, 0.03),
}


def audit_designs(rng, y, g0, g1, m):
    """One evaluation: the three audit designs at budget m. Returns {design: (est, lo, hi, labels)}."""
    n = y.size
    h = 2 * g0.astype(int) + g1.astype(int)  # 0 FF, 1 F->P, 2 P->F, 3 PP
    sizes = np.bincount(h, minlength=4)
    perm = rng.permutation(n)
    hp = h[perm]
    yp = y[perm]
    out = {}
    # stratified
    nl = allocate(sizes, m)
    x = np.array([yp[hp == c][:nl[c]].sum() for c in range(4)])
    est, lo, hi, _ = stratified_estimate(sizes, nl, x)
    out["stratified"] = (est, lo, hi, int(nl.sum()))
    # flips only: agreed cells taken as right (FF all fail, PP all pass)
    fs = sizes.copy(); fs[0] = fs[3] = 0
    nf = allocate(fs, m, guess=np.array([0.5, 0.5, 0.5, 0.5]), min_per=2)
    xf = np.array([yp[hp == c][:nf[c]].sum() for c in range(4)])
    W = sizes / n
    pf = np.where(nf > 0, xf / np.maximum(nf, 1), 0.0)
    ptf = (xf + 1) / (nf + 2)
    fpc = np.where(sizes > 1, (sizes - nf) / np.maximum(sizes - 1, 1), 0.0)
    est = W[3] + W[1] * pf[1] + W[2] * pf[2]
    var = sum(W[c] ** 2 * ptf[c] * (1 - ptf[c]) / nf[c] * fpc[c] for c in (1, 2) if nf[c] > 0)
    se = math.sqrt(var)
    out["flips_only"] = (est, max(0.0, est - Z * se), min(1.0, est + Z * se), int(nf.sum()))
    # simple random audit of m runs (the first m of the permutation)
    xs = int(yp[:m].sum())
    lo, hi = wilson(xs, m)
    out["random"] = (xs / m, float(lo), float(hi), m)
    return out


def round3(rng, scale):
    """True pass rate: flips only, random, or stratified audit?"""
    reps = max(200, int(2000 * scale))
    n = 2000
    budgets = [50, 100, 200]
    out = {"n_runs": n, "reps": reps, "budgets": budgets, "cells": {}}
    mins = {d: 1.0 for d in ("stratified", "flips_only", "random")}
    ratio = []
    for cname, (pair, theta, s) in R3_CELLS.items():
        p = dict(PAIRS[pair]); p["s0"] = s; p["s1"] = s
        cell = {}
        acc = {m: {d: [] for d in mins} for m in budgets}
        truth = []
        for _ in range(reps):
            y, g0, g1 = simulate(rng, n, theta, **p)
            t = y.mean()
            truth.append(t)
            for m in budgets:
                for d, (est, lo, hi, used) in audit_designs(rng, y, g0, g1, m).items():
                    acc[m][d].append((lo <= t <= hi, hi - lo, est - t, used))
        for m in budgets:
            cm = {}
            for d, rows in acc[m].items():
                a = np.array(rows, float)
                cov = a[:, 0].mean()
                cm[d] = {"coverage": r3(cov), "width": r3(a[:, 1].mean()), "bias": r3(a[:, 2].mean()),
                         "labels": r3(a[:, 3].mean())}
                mins[d] = min(mins[d], cov)
            ratio.append(cm["stratified"]["width"] / cm["random"]["width"])
            cell[f"m{m}"] = cm
        cell["mean_truth"] = r3(np.mean(truth))
        out["cells"][cname] = cell
    out["min_cov"] = {d: r3(v) for d, v in mins.items()}
    out["min_ratio_strat_over_random"] = r3(min(ratio))
    out["max_ratio_strat_over_random"] = r3(max(ratio))
    return out


R4_SCEN = {
    "old_loose": dict(fp0=[0.20, 0.02, 0.15, 0.03, 0.10], fp1=[0.03] * 5, fn0=[0.03] * 5, fn1=[0.03] * 5),
    "new_strict": dict(fp0=[0.05] * 5, fp1=[0.05] * 5, fn0=[0.03] * 5, fn1=[0.02, 0.02, 0.15, 0.02, 0.02]),
}
R4_THETA = [0.40, 0.44, 0.48, 0.52, 0.56]


def stratified_audit(rng, y, g0, g1, m):
    """Stratified audit of one agent's runs at budget m: (estimate, standard error)."""
    h = 2 * g0.astype(int) + g1.astype(int)
    sizes = np.bincount(h, minlength=4)
    perm = rng.permutation(y.size)
    hp, yp = h[perm], y[perm]
    nl = allocate(sizes, m)
    x = np.array([yp[hp == c][:nl[c]].sum() for c in range(4)])
    est, _, _, se = stratified_estimate(sizes, nl, x)
    return est, se


def round4(rng, scale):
    """Leaderboards: does the grader change reorder agents, and can a per-agent audit tell?"""
    reps = max(100, int(1000 * scale))
    n = 400
    K = len(R4_THETA)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    out = {"n_runs_per_agent": n, "agents": K, "reps": reps, "pairs": len(pairs), "budgets": [50, 100],
           "theta": R4_THETA, "shared": 0.03, "scenarios": {}}
    worst_wrong = 0.0
    for sname, sc in R4_SCEN.items():
        st = {"old_right": 0, "new_right": 0, "swapped": 0, "considered": 0,
              "net_abs_max": [], "flip_share": [], "true_top_old": 0, "true_top_new": 0}
        aud = {m: {"declared": 0, "wrong": 0, "right": 0} for m in out["budgets"]}
        for _ in range(reps):
            T, O, Nw = np.zeros(K), np.zeros(K), np.zeros(K)
            ests = {m: np.zeros((K, 2)) for m in out["budgets"]}
            for a in range(K):
                y, g0, g1 = simulate(rng, n, R4_THETA[a], sc["fp0"][a], sc["fn0"][a], sc["fp1"][a], sc["fn1"][a],
                                     0.03, 0.03)
                T[a], O[a], Nw[a] = y.mean(), g0.mean(), g1.mean()
                st["flip_share"].append(np.mean(g0 != g1))
                for m in out["budgets"]:
                    ests[m][a] = stratified_audit(rng, y, g0, g1, m)
            st["true_top_old"] += int(np.argmax(O) == np.argmax(T))
            st["true_top_new"] += int(np.argmax(Nw) == np.argmax(T))
            for i, j in pairs:
                td = np.sign(T[j] - T[i])
                if td == 0:
                    continue
                st["considered"] += 1
                st["old_right"] += int(np.sign(O[j] - O[i]) == td)
                st["new_right"] += int(np.sign(Nw[j] - Nw[i]) == td)
                st["swapped"] += int(np.sign(O[j] - O[i]) * np.sign(Nw[j] - Nw[i]) < 0)
                for m in out["budgets"]:
                    d = ests[m][j, 0] - ests[m][i, 0]
                    se = math.hypot(ests[m][j, 1], ests[m][i, 1])
                    lo, hi = d - Z * se, d + Z * se
                    if lo > 0 or hi < 0:
                        aud[m]["declared"] += 1
                        if np.sign(d) == td:
                            aud[m]["right"] += 1
                        else:
                            aud[m]["wrong"] += 1
        c = st["considered"]
        res = {"pairs_considered": c,
               "old_order_right": r3(st["old_right"] / c), "new_order_right": r3(st["new_right"] / c),
               "swapped": r3(st["swapped"] / c), "mean_flip_share": r3(np.mean(st["flip_share"])),
               "top_right_old": r3(st["true_top_old"] / reps), "top_right_new": r3(st["true_top_new"] / reps)}
        for m in out["budgets"]:
            res[f"m{m}"] = {"declared": r3(aud[m]["declared"] / c), "right": r3(aud[m]["right"] / c),
                            "wrong": r3(aud[m]["wrong"] / c)}
            worst_wrong = max(worst_wrong, aud[m]["wrong"] / c)
        out["scenarios"][sname] = res
    out["max_wrong"] = r3(worst_wrong)
    return out


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def main(argv):
    scale = 1.0
    ids = []
    i = 0
    while i < len(argv):
        if argv[i] == "--scale":
            scale = float(argv[i + 1]); i += 2
        else:
            ids.append(argv[i]); i += 1
    ids = ids or list(ROUNDS)
    res = {}
    for k in ids:
        rng = np.random.default_rng([SEED, int(k[1:])])
        res[k] = ROUNDS[k](rng, scale)
    code = Path(__file__).read_text()
    out = {"seed": SEED, "scale": scale, "code_sha256": hashlib.sha256(code.encode()).hexdigest(), "results": res}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
