# grader-change-audit

[![CI](https://github.com/The-Science-of-Insight/grader-change-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/grader-change-audit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-grader-change-audit.svg)](https://pypi.org/project/soi-grader-change-audit/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/grader-change-audit/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, auditing a few dozen flipped runs picked clearly better graders.**

grader_swap_audit is a Python tool: given old and new grader verdicts on the same stored runs, it counts flips each way, plans a human audit, estimates which grader is more accurate, estimates the true pass rate with an interval and checks whether agents stay ordered. Use it after changing a grader. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `grader_swap_audit`. Import it as `grader_change_audit`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agentic evaluation case study (2026-12-17): [overview](https://insight.agenticstandardmodel.ai/evals/2026-12-17/case/) · [paper](https://insight.agenticstandardmodel.ai/evals/2026-12-17/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/evals/2026-12-17/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/evals/2026-12-17/case/graph/).

## Install

```bash
pip install soi-grader-change-audit
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import grader_change_audit
```

```bash
grader-change-audit --help          # or: python -m grader_change_audit --help
```

| Function |
|---|
| `cells(old, new)` |
| `mcnemar_exact_p(f2p, p2f)` |
| `flip_report(old, new, agent=None)` |
| `allocate(sizes, m, guess=GUESS, min_per=2)` |
| `plan_audit(old, new, budget, mode="pass_rate", seed=None, guess=(0.05, 0.5, 0.5, 0.05))` |
| `wilson(x, n, z=Z)` |
| `compare_graders(old, new, idx, human)` |
| `stratified_estimate(sizes, n_lab, x_pass)` |
| `estimate_pass_rate(old, new, idx, human)` |
| `order_agents(estimates)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
grader_swap_audit 0.1.0: audit a grader change on stored agent runs.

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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/grader-change-audit/](https://the-science-of-insight.github.io/grader-change-audit/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
