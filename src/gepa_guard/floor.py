"""Protected checks on rows outside the minibatch."""

import threading
from collections import Counter
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

from gepa_guard._fingerprint import candidate_fingerprint
from gepa_guard._scores import (
    is_pass,
    is_score,
    is_unscored,
    loss_budget,
    protected_names,
)
from gepa_guard.exceptions import UnscoredCheckError
from gepa_guard.records import FloorRegression


class Evaluator(Protocol):
    """Scores rows of a floor with a candidate."""

    def __call__(
        self, rows: Sequence[Any], candidate: Mapping[str, str], /
    ) -> Sequence[Mapping[str, float | None]]:
        """Return the objective scores of each row.

        Parameters
        ----------
        rows : sequence
            Rows of the floor to score.
        candidate : mapping of str to str
            Component name to component text.

        Returns
        -------
        sequence of mapping of str to float or None
            One mapping of objective name to score per row, in the order of
            `rows`. A protected score is 0, 1 or None. A check that is left
            out or is None has no score, for example after an error.
        """


@dataclass(frozen=True)
class FloorConfig:
    """Settings for a `ProtectedFloor`.

    Parameters
    ----------
    cache_size : int, default 128
        Number of candidates whose results are kept. 0 turns the cache off.
    batch_size : int, default 1
        Number of rows passed to one call of the evaluator.
    tolerance : int, default 0
        Number of protected cases of the reference that a candidate may lose
        and still hold the floor.

    Raises
    ------
    ValueError
        If `cache_size` is negative, `batch_size` is below 1, or `tolerance`
        is not an integer of 0 or more.
    """

    cache_size: int = 128
    batch_size: int = 1
    tolerance: int = 0

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.cache_size < 0:
            raise ValueError("cache_size must be zero or positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        loss_budget("tolerance", self.tolerance)


class ProtectedFloor:
    """Protected checks a reference candidate passed, checked again for each candidate.

    Calls from several threads run one at a time.

    Parameters
    ----------
    evaluate : Evaluator
        Takes a sequence of rows and a candidate. Returns one objectives mapping
        per row, in the same order.
    rows : sequence
        Rows of the floor.
    protected : iterable of str
        Objective names to protect.
    config : FloorConfig, optional
        Settings. The defaults of `FloorConfig` apply when omitted.
    ids : sequence of hashable or None, optional
        The gepa data id of each row in the trainset, in the order of `rows`.
        For a list trainset, the id is the position in the trainset. None marks
        a row that is not in the trainset.

    Raises
    ------
    ValueError
        If `protected` is a string, holds no names, or holds an empty or
        non-string name. Also if `ids` does not hold one id per row, or holds
        an id more than once.
    """

    def __init__(
        self,
        evaluate: Evaluator,
        rows: Sequence[Any],
        protected: Iterable[str],
        config: FloorConfig | None = None,
        ids: Sequence[Hashable | None] | None = None,
    ) -> None:
        self.protected = protected_names(protected)
        self.config = config if config is not None else FloorConfig()
        self._evaluate = evaluate
        self._rows = tuple(rows)
        self._row_of = _row_index(ids, len(self._rows))
        self._required: dict[int, tuple[str, ...]] | None = None
        self._failures: Counter[int] = Counter()
        self._cache: dict[str, tuple[FloorRegression, ...]] = {}
        self._evaluations = 0
        self._lock = threading.Lock()

    @classmethod
    def from_adapter(
        cls,
        adapter: Any,
        rows: Sequence[Any],
        protected: Iterable[str],
        config: FloorConfig | None = None,
        ids: Sequence[Hashable | None] | None = None,
    ) -> Self:
        """Build a floor that scores rows with a gepa adapter.

        The floor calls ``adapter.evaluate(rows, candidate, capture_traces=False)``
        and reads the ``objective_scores`` of the result.

        Parameters
        ----------
        adapter : object
            A gepa adapter, or an object with the same ``evaluate`` method.
        rows : sequence
            Rows of the floor, in the form the adapter takes.
        protected : iterable of str
            Objective names to protect.
        config : FloorConfig, optional
            Settings. The defaults of `FloorConfig` apply when omitted.
        ids : sequence of hashable or None, optional
            The gepa data id of each row in the trainset, in the order of
            `rows`. For a list trainset, the id is the position in the
            trainset. None marks a row that is not in the trainset.

        Returns
        -------
        ProtectedFloor
            An unmeasured floor.
        """
        return cls(_AdapterEvaluator(adapter), rows, protected, config, ids)

    @property
    def measured(self) -> bool:
        """Whether `measure` has recorded a reference."""
        return self._required is not None

    @property
    def n_rows(self) -> int:
        """Rows with at least one protected check the reference passed."""
        return len(self._required or {})

    @property
    def n_cases(self) -> int:
        """Protected checks the reference passed, counted per row and check."""
        return sum(len(checks) for checks in (self._required or {}).values())

    @property
    def evaluations(self) -> int:
        """Rows scored so far."""
        return self._evaluations

    def measure(self, reference: Mapping[str, str]) -> dict[str, int]:
        """Score every row with the reference and record the checks it passed.

        Rows are scored in batches of `FloorConfig.batch_size`.

        Parameters
        ----------
        reference : mapping of str to str
            The candidate that defines the floor, normally the seed.

        Returns
        -------
        dict of str to int
            Recorded cases per protected check. A check that the reference
            fails on every row has 0 cases.

        Raises
        ------
        ValueError
            If no row has a score for a protected check, or if `evaluate`
            returns the wrong number of results or a protected score that is
            not 0, 1 or None. The floor then keeps its earlier state.
        """
        with self._lock:
            return self._measure(reference)

    def measure_scores(
        self, scores: Sequence[Mapping[str, float | None]]
    ) -> dict[str, int]:
        """Record the checks the reference passed, from scores the caller has.

        The floor does not call the evaluator.

        Parameters
        ----------
        scores : sequence of mapping of str to float or None
            The objective scores of the reference. One mapping per row, in the
            order of the floor rows.

        Returns
        -------
        dict of str to int
            Recorded cases per protected check. A check that the reference
            fails on every row has 0 cases.

        Raises
        ------
        ValueError
            If `scores` does not hold one mapping per row, if a protected score
            is not 0, 1 or None, or if no row has a score for a protected
            check. The floor then keeps its earlier state.
        """
        if len(scores) != len(self._rows):
            raise ValueError(
                f"got {len(scores)} scores, expected {len(self._rows)}. "
                "Give one objectives mapping per floor row."
            )
        for index, objectives in enumerate(scores):
            _check_scores(index, self.protected, objectives)
        with self._lock:
            return self._record(enumerate(scores))

    def regressions(
        self,
        candidate: Mapping[str, str],
        known: Mapping[Any, Mapping[str, float | None]] | None = None,
    ) -> tuple[FloorRegression, ...]:
        """Return the protected checks the reference passed and the candidate fails.

        Rows with known scores are checked first, as one batch, and are not
        scored. Other rows are scored in batches of `FloorConfig.batch_size`.
        Checking stops after the first batch with a regression or a missing
        score. Rows that regressed before are scored first. A result with a
        missing score is not cached.

        Parameters
        ----------
        candidate : mapping of str to str
            The candidate to check.
        known : mapping of hashable to mapping of str to float or None, optional
            Objective scores of the candidate, keyed by gepa data id. The floor
            uses them for its rows with the same id. It scores a row when a
            known protected score of the row is left out or is None.

        Returns
        -------
        tuple of FloorRegression
            Empty when the candidate holds the floor. Otherwise the result of
            `losses`.

        Raises
        ------
        RuntimeError
            If `measure` was not called first.
        UnscoredCheckError
            If the first such batch has no regression and has no score for a
            check that the reference passed.
        ValueError
            If `evaluate` returns the wrong number of results, or if a scored
            or known protected score is not 0, 1 or None.
        """
        found = self.losses(candidate, known)
        return found if len(found) > self.config.tolerance else ()

    def losses(
        self,
        candidate: Mapping[str, str],
        known: Mapping[Any, Mapping[str, float | None]] | None = None,
    ) -> tuple[FloorRegression, ...]:
        """Return the protected checks of the reference that the candidate failed.

        Rows are checked as in `regressions`. Checking stops after the first
        batch that takes the losses past `FloorConfig.tolerance`, or after the
        first batch with a missing score and no more losses than that. A
        candidate that holds the floor is checked on every row.

        Parameters
        ----------
        candidate : mapping of str to str
            The candidate to check.
        known : mapping of hashable to mapping of str to float or None, optional
            Objective scores of the candidate, keyed by gepa data id, as in
            `regressions`.

        Returns
        -------
        tuple of FloorRegression
            The failed checks of every row checked, in row order. The
            candidate holds the floor when there are at most
            `FloorConfig.tolerance` of them.

        Raises
        ------
        RuntimeError
            If `measure` was not called first.
        UnscoredCheckError
            If a batch has no score for a check that the reference passed and
            the losses so far are within `FloorConfig.tolerance`.
        ValueError
            If `evaluate` returns the wrong number of results, or if a scored
            or known protected score is not 0, 1 or None.
        """
        with self._lock:
            return self._losses(candidate, known or {})

    def _measure(self, reference: Mapping[str, str]) -> dict[str, int]:
        """Score every row with the reference and record the checks it passed."""
        scored: list[tuple[int, Mapping[str, float | None]]] = []
        for batch in self._batches(range(len(self._rows))):
            for index, objectives in zip(
                batch, self._score(batch, reference), strict=True
            ):
                _check_scores(index, self.protected, objectives)
                scored.append((index, objectives))
        return self._record(scored)

    def _record(
        self, scored: Iterable[tuple[int, Mapping[str, float | None]]]
    ) -> dict[str, int]:
        """Record the checks the reference passed, from validated scores."""
        required: dict[int, tuple[str, ...]] = {}
        seen: set[str] = set()
        for index, objectives in scored:
            seen.update(
                name for name in self.protected if not is_unscored(objectives, name)
            )
            passed = tuple(
                name for name in self.protected if is_pass(objectives.get(name))
            )
            if passed:
                required[index] = passed
        missing = ", ".join(repr(name) for name in self.protected if name not in seen)
        if missing:
            raise ValueError(
                f"no row of the floor has a score for {missing}. "
                "Check the protected names and the evaluate function."
            )
        counts = {
            name: sum(name in checks for checks in required.values())
            for name in self.protected
        }
        self._required = required
        self._failures.clear()
        self._cache.clear()
        return counts

    def _losses(
        self,
        candidate: Mapping[str, str],
        known: Mapping[Any, Mapping[str, float | None]],
    ) -> tuple[FloorRegression, ...]:
        """Return the losses of a candidate, from the cache when possible."""
        if self._required is None:
            raise RuntimeError("call measure() with a reference candidate first")
        key = candidate_fingerprint(candidate)
        if key in self._cache:
            return self._cache[key]
        found = self._find_losses(self._required, candidate, known)
        self._remember(key, found)
        return found

    def _find_losses(
        self,
        required: Mapping[int, tuple[str, ...]],
        candidate: Mapping[str, str],
        known: Mapping[Any, Mapping[str, float | None]],
    ) -> tuple[FloorRegression, ...]:
        """Return the failed checks of the rows checked, by row.

        Raises `UnscoredCheckError` for the first batch with a missing score
        while the losses are within the tolerance.
        """
        lost: list[FloorRegression] = []
        for batch in self._checked_batches(required, candidate, known):
            found, unscored = self._lost_in_batch(required, batch)
            lost.extend(found)
            if len(lost) > self.config.tolerance:
                break
            if unscored:
                raise unscored[0]
        return tuple(sorted(lost, key=lambda regression: regression.row))

    def _checked_batches(
        self,
        required: Mapping[int, tuple[str, ...]],
        candidate: Mapping[str, str],
        known: Mapping[Any, Mapping[str, float | None]],
    ) -> Iterator[list[tuple[int, Mapping[str, float | None]]]]:
        """Yield the scores of each batch of floor rows, scoring them lazily.

        Rows with known scores come first, as one batch. Scored rows follow in
        priority order. A regressed row is checked first for the next candidate.
        """
        reused = {
            index: known[data_id]
            for data_id, index in self._row_of.items()
            if index in required
            and data_id in known
            and not any(is_unscored(known[data_id], name) for name in required[index])
        }
        yield list(reused.items())
        order = sorted(
            (row for row in required if row not in reused),
            key=lambda row: (-self._failures[row], row),
        )
        for batch in self._batches(order):
            yield list(zip(batch, self._score(batch, candidate), strict=True))

    def _lost_in_batch(
        self,
        required: Mapping[int, tuple[str, ...]],
        batch: Iterable[tuple[int, Mapping[str, float | None]]],
    ) -> tuple[tuple[FloorRegression, ...], list[UnscoredCheckError]]:
        """Return the failed checks and the missing scores of one batch."""
        regressed: list[FloorRegression] = []
        unscored: list[UnscoredCheckError] = []
        for index, objectives in batch:
            _check_scores(index, self.protected, objectives)
            found = _lost(index, required[index], objectives)
            regressed.extend(found)
            if found:
                self._failures[index] += 1
            unscored.extend(
                UnscoredCheckError(index, name)
                for name in required[index]
                if is_unscored(objectives, name)
            )
        return tuple(regressed), unscored

    def _batches(self, indices: Sequence[int]) -> Iterator[Sequence[int]]:
        """Split row indices into batches of `FloorConfig.batch_size`."""
        size = self.config.batch_size
        for start in range(0, len(indices), size):
            yield indices[start : start + size]

    def _score(
        self, indices: Sequence[int], candidate: Mapping[str, str]
    ) -> Sequence[Mapping[str, float | None]]:
        """Score a batch of rows with one call to `evaluate`."""
        self._evaluations += len(indices)
        scored = self._evaluate([self._rows[index] for index in indices], candidate)
        if len(scored) != len(indices):
            raise ValueError(
                f"evaluate returned {len(scored)} results, expected {len(indices)}"
            )
        return scored

    def _remember(self, key: str, found: tuple[FloorRegression, ...]) -> None:
        """Cache a result and evict the oldest entry when the cache is full."""
        if self.config.cache_size == 0:
            return
        if len(self._cache) >= self.config.cache_size:
            del self._cache[next(iter(self._cache))]
        self._cache[key] = found


def _row_index(
    ids: Sequence[Hashable | None] | None, n_rows: int
) -> dict[Hashable, int]:
    """Return the row index of each gepa data id."""
    if ids is None:
        return {}
    if len(ids) != n_rows:
        raise ValueError(f"ids must hold one id per row, got {len(ids)} for {n_rows}")
    named = [
        (data_id, index) for index, data_id in enumerate(ids) if data_id is not None
    ]
    row_of = dict(named)
    if len(row_of) != len(named):
        raise ValueError("ids must be unique")
    return row_of


def _lost(
    row: int, checks: Sequence[str], objectives: Mapping[str, float | None]
) -> tuple[FloorRegression, ...]:
    """Return the protected checks of a row that the candidate failed."""
    return tuple(
        FloorRegression(row=row, check=check)
        for check in checks
        if not is_pass(objectives.get(check)) and not is_unscored(objectives, check)
    )


def _check_scores(
    row: int, names: Iterable[str], objectives: Mapping[str, float | None]
) -> None:
    """Raise when a protected score of a floor row is not 0, 1 or None."""
    for name in names:
        if name in objectives and not is_score(objectives[name]):
            raise ValueError(
                f"evaluate returned a non-binary score {objectives[name]!r} "
                f"for {name!r} at floor row {row}"
            )


class _AdapterEvaluator:
    """Evaluator that scores rows with a gepa adapter."""

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter

    def __call__(
        self, rows: Sequence[Any], candidate: Mapping[str, str], /
    ) -> Sequence[Mapping[str, float | None]]:
        """Return the objective scores the adapter gives each row."""
        result = self.adapter.evaluate(
            list(rows), dict(candidate), capture_traces=False
        )
        scores = getattr(result, "objective_scores", None)
        if scores is None:
            raise ValueError(
                "the adapter returned no objective_scores. "
                "It must score every protected check."
            )
        return scores
