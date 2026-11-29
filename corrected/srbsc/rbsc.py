"""Weighted red-blue set cover (RBSC) instances.

A weighted RBSC instance consists of red elements with non-negative weights, blue
elements, and a family of sets, each containing some reds and some blues.  A *cover*
is a sub-family whose union contains every blue element; its cost is the total weight
of the red elements in the union.  The goal is a cover of minimum cost.

Everything in this package works on the index form defined here: reds are
``0..n_reds-1``, blues are ``0..n_blues-1`` and sets are ``0..n_sets-1``.
"""
from __future__ import annotations

from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np

__all__ = ["RBSCInstance", "harmonic", "merge_near_ties"]


def harmonic(m: int) -> float:
    """The m-th harmonic number H(m) = 1 + 1/2 + ... + 1/m (H(0) = 0)."""
    return float(sum(1.0 / i for i in range(1, int(m) + 1)))


def merge_near_ties(values, rel_tol: float = 1e-9) -> np.ndarray:
    """Replace values that agree up to rounding error by the largest value of their group.

    Set weights are sums of floating-point products (for example ``sum_xi p_xi * count``),
    so two weights that are equal in exact arithmetic can differ in the last bits.  The
    threshold rules select *every* set whose weight is at most a threshold; applied to the
    raw floats they would split such ties and try selections that the rule, as stated in
    exact arithmetic, never considers.

    Values are sorted, and a value joins the current group when it exceeds the group's
    smallest value by at most ``rel_tol`` times the larger of the two in absolute value.
    The tolerance is purely relative, so zero is never merged with a positive value, and
    every group spans at most that tolerance.
    """
    values = np.asarray(values, dtype=float)
    out = values.copy()
    if values.size == 0:
        return out
    order = np.argsort(values, kind="stable")
    group = [order[0]]
    for i in order[1:]:
        first = values[group[0]]
        if values[i] - first > rel_tol * max(abs(values[i]), abs(first)):
            out[group] = values[group[-1]]
            group = []
        group.append(i)
    out[group] = values[group[-1]]
    return out


class RBSCInstance:
    """A weighted red-blue set cover instance in index form.

    Parameters
    ----------
    weights:
        ``weights[r]`` is the (non-negative) weight of red element ``r``.
    n_blues:
        Number of blue elements.
    set_reds, set_blues:
        ``set_reds[s]`` / ``set_blues[s]`` are the red / blue elements of set ``s``.
    set_labels:
        Optional labels for the sets (used only for reporting).
    """

    def __init__(
        self,
        weights: Sequence[float],
        n_blues: int,
        set_reds: Sequence[Iterable[int]],
        set_blues: Sequence[Iterable[int]],
        set_labels: Sequence[Hashable] | None = None,
    ) -> None:
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.ndim != 1:
            raise ValueError("weights must be one-dimensional")
        if np.any(self.weights < 0):
            raise ValueError("red weights must be non-negative")
        self.n_blues = int(n_blues)
        self.set_reds = tuple(tuple(sorted(set(int(r) for r in reds))) for reds in set_reds)
        self.set_blues = tuple(tuple(sorted(set(int(b) for b in blues))) for blues in set_blues)
        if len(self.set_reds) != len(self.set_blues):
            raise ValueError("set_reds and set_blues must have the same length")
        for reds in self.set_reds:
            if reds and not (0 <= reds[0] and reds[-1] < self.n_reds):
                raise ValueError("red index out of range")
        for blues in self.set_blues:
            if blues and not (0 <= blues[0] and blues[-1] < self.n_blues):
                raise ValueError("blue index out of range")
        self.set_labels = tuple(set_labels) if set_labels is not None else tuple(range(self.n_sets))
        if len(self.set_labels) != self.n_sets:
            raise ValueError("set_labels must have one entry per set")
        # r(S): total red weight of each set.
        self.set_weights = np.array(
            [float(self.weights[list(reds)].sum()) if reds else 0.0 for reds in self.set_reds]
        )
        # r(S) with rounding-error ties merged: used to decide which sets lie below a threshold.
        self.weight_levels = merge_near_ties(self.set_weights)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_labeled(
        cls,
        red_weights: Mapping[Hashable, float],
        blues: Iterable[Hashable],
        sets: Mapping[Hashable, Iterable[Hashable]],
    ) -> "RBSCInstance":
        """Build an instance from labelled elements.

        ``red_weights`` maps every red element to its weight, ``blues`` lists the blue
        elements and ``sets`` maps a set label to the elements it contains.  Elements of
        a set that are neither red nor blue raise an error.
        """
        red_index = {r: i for i, r in enumerate(red_weights)}
        blue_index = {b: i for i, b in enumerate(blues)}
        if set(red_index) & set(blue_index):
            raise ValueError("an element cannot be both red and blue")
        set_reds, set_blues, labels = [], [], []
        for label, members in sets.items():
            reds, blue_members = [], []
            for e in members:
                if e in red_index:
                    reds.append(red_index[e])
                elif e in blue_index:
                    blue_members.append(blue_index[e])
                else:
                    raise ValueError(f"element {e!r} of set {label!r} is neither red nor blue")
            set_reds.append(reds)
            set_blues.append(blue_members)
            labels.append(label)
        inst = cls(list(red_weights.values()), len(blue_index), set_reds, set_blues, labels)
        inst.red_labels = tuple(red_index)
        inst.blue_labels = tuple(blue_index)
        return inst

    # ------------------------------------------------------------------ basic quantities
    @property
    def n_reds(self) -> int:
        return int(self.weights.shape[0])

    @property
    def n_sets(self) -> int:
        return len(self.set_reds)

    @property
    def incidences(self) -> int:
        """I = sum over sets of the number of blues they contain."""
        return sum(len(b) for b in self.set_blues)

    @property
    def max_blues_per_set(self) -> int:
        """k = the largest number of blue elements in a single set."""
        return max((len(b) for b in self.set_blues), default=0)

    def blue_degrees(self) -> np.ndarray:
        """Number of sets containing each blue element."""
        deg = np.zeros(self.n_blues, dtype=int)
        for blues in self.set_blues:
            for b in blues:
                deg[b] += 1
        return deg

    def is_feasible(self) -> bool:
        """True iff every blue element lies in at least one set."""
        return bool(np.all(self.blue_degrees() > 0))

    # ------------------------------------------------------------------ solutions
    def covered_reds(self, selection: Iterable[int]) -> set[int]:
        out: set[int] = set()
        for s in selection:
            out.update(self.set_reds[s])
        return out

    def cost(self, selection: Iterable[int]) -> float:
        """Total weight of the red elements contained in the selected sets."""
        reds = self.covered_reds(selection)
        return float(self.weights[sorted(reds)].sum()) if reds else 0.0

    def uncovered(self, selection: Iterable[int]) -> set[int]:
        """Blue elements not contained in any selected set."""
        covered: set[int] = set()
        for s in selection:
            covered.update(self.set_blues[s])
        return set(range(self.n_blues)) - covered

    def is_cover(self, selection: Iterable[int]) -> bool:
        return not self.uncovered(selection)

    def prune(self, selection: Iterable[int]) -> list[int]:
        """Reverse-delete redundant sets from a cover.

        Sets are examined from heaviest to lightest; a set is dropped when every blue it
        contains is also contained in another set that is still selected.  The result is
        a cover whenever the input is, and it never costs more than the input.
        """
        selected = sorted(set(selection))
        count = np.zeros(self.n_blues, dtype=int)
        for s in selected:
            for b in self.set_blues[s]:
                count[b] += 1
        keep = set(selected)
        for s in sorted(selected, key=lambda t: (-self.set_weights[t], t)):
            if all(count[b] >= 2 for b in self.set_blues[s]):
                keep.discard(s)
                for b in self.set_blues[s]:
                    count[b] -= 1
        return sorted(keep)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"RBSCInstance(n_sets={self.n_sets}, n_reds={self.n_reds}, "
            f"n_blues={self.n_blues}, incidences={self.incidences})"
        )
