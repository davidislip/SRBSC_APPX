"""CMV-RBSC applied to the stochastic problems through their reductions to weighted RBSC."""
from __future__ import annotations

from dataclasses import dataclass

from srbsc import SRBSCFix, TwoStageSRBSC

from cmv_rbsc import CMVResult, cmv_rbsc

__all__ = ["CMVFixResult", "cmv_srbsc_fix", "cmv_two_stage"]


@dataclass
class CMVFixResult:
    first_stage: list[int]
    cost: float
    """Objective value of SRBSC-FIX (or RRBSC) for the first-stage sets of the cover."""
    cover_cost: float
    """Cost of the cover of the reduced instance (never below ``cost``)."""
    result: CMVResult


def cmv_srbsc_fix(instance: SRBSCFix, select_by: str = "first_stage", **options) -> CMVFixResult:
    """Run CMV-RBSC on the reduced instance of SRBSC-FIX (or of RRBSC when ``mu`` is infinite).

    In the reduced instance the penalty sets are *private*: their only red element lies in
    no other set.  The first-stage sets of the returned cover are the decision; its
    objective value is at most the cost of the cover.  With ``select_by="first_stage"`` the
    covers obtained for the different guesses and budgets are ranked by the objective value
    of their first-stage sets, with ``"cover"`` by their cost in the reduced instance.
    """
    if select_by not in ("first_stage", "cover"):
        raise ValueError("select_by must be 'first_stage' or 'cover'")
    rbsc = instance.to_rbsc()
    if select_by == "first_stage":
        options.setdefault("objective", lambda cover: instance.cost(instance.first_stage_of(cover)))
    result = cmv_rbsc(rbsc, **options)
    first_stage = instance.first_stage_of(result.selection)
    return CMVFixResult(first_stage, instance.cost(first_stage), result.cost, result)


def cmv_two_stage(instance: TwoStageSRBSC, **options):
    """Run CMV-RBSC on the reduced instance of general 2S-SRBSC.

    Returns ``(cost, first-stage sets, second-stage sets per scenario, CMVResult)``.
    """
    rbsc = instance.to_rbsc()
    result = cmv_rbsc(rbsc, **options)
    first, second = instance.split_cover(result.selection)
    return instance.cost(first, second), first, second, result
