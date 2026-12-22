"""Benchmark case for grader_swap_audit: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import grader_change_audit as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    old = (rng.random(n) < 0.6).astype(int)
    new = np.where(rng.random(n) < 0.1, 1 - old, old)
    return lambda: (tool.flip_report(old, new), tool.plan_audit(old, new, 100, seed=0))
