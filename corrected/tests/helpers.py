"""Random small instances shared by the tests."""
from __future__ import annotations

import math
import random

from srbsc import RBSCInstance, SRBSCFix, TwoStageSRBSC


def random_rbsc(rng: random.Random, max_sets: int = 8, max_reds: int = 8, max_blues: int = 6,
                weighted: bool = True) -> RBSCInstance:
    """A feasible random weighted RBSC instance."""
    n_sets = rng.randint(1, max_sets)
    n_reds = rng.randint(0, max_reds)
    n_blues = rng.randint(1, max_blues)
    density_r, density_b = rng.uniform(0.1, 0.8), rng.uniform(0.1, 0.8)
    if weighted:
        style = rng.choice(["uniform", "integer", "with_zeros", "heavy_tail"])
        weights = {
            "uniform": lambda: rng.uniform(0.1, 3.0),
            "integer": lambda: float(rng.randint(1, 4)),
            "with_zeros": lambda: rng.choice([0.0, 0.0, 1.0, 2.5]),
            "heavy_tail": lambda: rng.choice([0.05, 0.05, 0.05, 10.0]),
        }[style]
        w = [weights() for _ in range(n_reds)]
    else:
        w = [1.0] * n_reds
    set_reds = [[r for r in range(n_reds) if rng.random() < density_r] for _ in range(n_sets)]
    set_blues = [[b for b in range(n_blues) if rng.random() < density_b] for _ in range(n_sets)]
    for b in range(n_blues):  # make the instance feasible
        if not any(b in blues for blues in set_blues):
            set_blues[rng.randrange(n_sets)].append(b)
    return RBSCInstance(w, n_blues, set_reds, set_blues)


def random_fix(rng: random.Random, max_sets: int = 6, max_scenarios: int = 4, max_elem: int = 6,
               mu: float | None = None, uniform_probs: bool | None = None) -> SRBSCFix:
    """A random SRBSC-FIX instance (possibly with scenarios that contain no blue element)."""
    n = rng.randint(1, max_sets)
    s = rng.randint(1, max_scenarios)
    e = rng.randint(1, max_elem)
    if uniform_probs is None:
        uniform_probs = rng.random() < 0.5
    if uniform_probs:
        probs = [1.0 / s] * s
    else:
        raw = [rng.uniform(0.2, 1.0) for _ in range(s)]
        probs = [x / sum(raw) for x in raw]
    p_blue, density = rng.uniform(0.1, 0.6), rng.uniform(0.15, 0.7)
    reds, blues = [], []
    sets = [[] for _ in range(n)]
    for _ in range(s):
        b = [x for x in range(e) if rng.random() < p_blue]
        reds.append([x for x in range(e) if x not in b])
        blues.append(b)
        for j in range(n):
            sets[j].append([x for x in range(e) if rng.random() < density])
    if mu is None:
        mu = rng.choice([0.0, 0.3, 1.0, 2.5, 8.0, 50.0])
    return SRBSCFix(probs, reds, blues, sets, mu)


def make_robust_feasible(instance: SRBSCFix, rng: random.Random) -> SRBSCFix:
    """Add every uncovered blue element to a random set so that covering everything is possible."""
    sets = [[set(m) for m in per_scenario] for per_scenario in instance.sets]
    for xi in range(instance.n_scenarios):
        for b in instance.blues[xi]:
            if not any(b in sets[j][xi] for j in range(instance.n_sets)):
                sets[rng.randrange(instance.n_sets)][xi].add(b)
    return SRBSCFix(instance.probs, instance.reds, instance.blues, sets, math.inf)


def random_two_stage(rng: random.Random) -> TwoStageSRBSC:
    """A small feasible general 2S-SRBSC instance."""
    n = rng.randint(1, 3)
    s = rng.randint(1, 3)
    e0, e = rng.randint(1, 4), rng.randint(1, 4)
    raw = [rng.uniform(0.2, 1.0) for _ in range(s)]
    probs = [x / sum(raw) for x in raw]
    blues0 = [x for x in range(e0) if rng.random() < 0.4]
    reds0 = [x for x in range(e0) if x not in blues0]
    sets0 = [[x for x in range(e0) if rng.random() < 0.5] for _ in range(n)]
    for b in blues0:  # first-stage blues must be coverable by first-stage sets
        if not any(b in m for m in sets0):
            sets0[rng.randrange(n)].append(b)
    reds, blues, recourse = [], [], []
    sets = [[] for _ in range(n)]
    for _ in range(s):
        b = [x for x in range(e) if rng.random() < 0.45]
        reds.append([x for x in range(e) if x not in b])
        blues.append(b)
        for j in range(n):
            sets[j].append([x for x in range(e) if rng.random() < 0.4])
        m = rng.randint(1, 3)
        rec = [[x for x in range(e) if rng.random() < 0.5] for _ in range(m)]
        for x in b:  # every scenario blue is coverable by some recourse set
            if not any(x in t for t in rec):
                rec[rng.randrange(m)].append(x)
        recourse.append(rec)
    sigma = rng.choice([1.0, 1.5, 3.0])
    return TwoStageSRBSC(reds0, blues0, sets0, probs, reds, blues, sets, recourse, sigma)
