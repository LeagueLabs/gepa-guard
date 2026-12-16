"""Records of what the guard found and decided."""

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Regression:
    """A protected check the parent passed and the candidate failed in the minibatch.

    Parameters
    ----------
    row : int
        Position of the row in the minibatch.
    check : str
        Name of the protected objective.
    data_id : hashable, optional
        gepa id of the row in the dataset, when the proposal carries it.
    """

    row: int
    check: str
    data_id: Hashable | None = None


@dataclass(frozen=True)
class FloorRegression:
    """A protected check the reference passed and the candidate failed in the floor.

    Parameters
    ----------
    row : int
        Position of the row in the floor.
    check : str
        Name of the protected objective.
    """

    row: int
    check: str


@dataclass
class VetoStats:
    """Counts of the decisions a guard made.

    Parameters
    ----------
    proposals : int
        Proposals decided.
    accepted : int
        Proposals accepted.
    vetoed_unverifiable : int
        Proposals rejected because their protected checks could not be read,
        or had no score for a pass of the parent or the reference.
    vetoed_subsample : int
        Proposals rejected for a protected regression in the minibatch.
    vetoed_floor : int
        Proposals rejected for a protected regression in the floor.
    vetoed_by_base : int
        Proposals rejected by the base criterion.
    vetoed_subsample_base_accepted : int
        Minibatch vetoes of proposals that the base criterion accepts.
    checked : collections.Counter
        Protected passes of the parent compared in the minibatch, per check.
    regressed : collections.Counter
        Protected regressions found in the minibatch or the floor, per check.
    vetoed_floor_unverifiable : int
        Proposals rejected because the floor had no score for a pass of the
        reference. They are also counted in `vetoed_unverifiable`.
    minibatch_tolerance : int
        Protected passes of the parent that a candidate may lose in the
        minibatch.
    floor_tolerance : int
        Protected passes of the reference that a candidate may lose in the
        floor.
    tolerated_subsample : collections.Counter
        Minibatch losses of the proposals that passed the minibatch check,
        per check.
    tolerated_floor : collections.Counter
        Floor losses of the accepted proposals, per check.
    accepted_with_loss : int
        Accepted proposals with at least one tolerated loss.
    """

    proposals: int = 0
    accepted: int = 0
    vetoed_unverifiable: int = 0
    vetoed_subsample: int = 0
    vetoed_floor: int = 0
    vetoed_by_base: int = 0
    vetoed_subsample_base_accepted: int = 0
    checked: Counter[str] = field(default_factory=Counter)
    regressed: Counter[str] = field(default_factory=Counter)
    vetoed_floor_unverifiable: int = 0
    minibatch_tolerance: int = 0
    floor_tolerance: int = 0
    tolerated_subsample: Counter[str] = field(default_factory=Counter)
    tolerated_floor: Counter[str] = field(default_factory=Counter)
    accepted_with_loss: int = 0

    @property
    def vetoed_by_guard(self) -> int:
        """Proposals rejected for a protected regression in the minibatch or floor."""
        return self.vetoed_subsample + self.vetoed_floor

    @property
    def overrode_base(self) -> int:
        """Vetoes of proposals that the base criterion accepts.

        Every floor veto counts, because the floor runs only after the base
        criterion accepts.
        """
        return self.vetoed_subsample_base_accepted + self.vetoed_floor

    def as_dict(self) -> dict[str, Any]:
        """Return the counts as a plain dictionary.

        Returns
        -------
        dict
            Every count, `vetoed_by_guard` and `overrode_base`. `checked` and
            `regressed` are sorted by check name. A `tolerance` block with the
            budgets and the tolerated counts is added when a budget is above 0.
        """
        counts = {
            "proposals": self.proposals,
            "accepted": self.accepted,
            "vetoed_by_guard": self.vetoed_by_guard,
            "vetoed_subsample": self.vetoed_subsample,
            "vetoed_floor": self.vetoed_floor,
            "vetoed_unverifiable": self.vetoed_unverifiable,
            "vetoed_floor_unverifiable": self.vetoed_floor_unverifiable,
            "vetoed_by_base": self.vetoed_by_base,
            "vetoed_subsample_base_accepted": self.vetoed_subsample_base_accepted,
            "overrode_base": self.overrode_base,
            "checked": dict(sorted(self.checked.items())),
            "regressed": dict(sorted(self.regressed.items())),
        }
        if self.minibatch_tolerance or self.floor_tolerance:
            counts["tolerance"] = self._tolerance()
        return counts

    def _tolerance(self) -> dict[str, Any]:
        """Return the budgets and the tolerated counts."""
        return {
            "minibatch": self.minibatch_tolerance,
            "floor": self.floor_tolerance,
            "tolerated_subsample": dict(sorted(self.tolerated_subsample.items())),
            "tolerated_floor": dict(sorted(self.tolerated_floor.items())),
            "accepted_with_loss": self.accepted_with_loss,
        }
