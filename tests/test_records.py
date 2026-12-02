from collections import Counter
from dataclasses import FrozenInstanceError

import pytest

from gepa_guard import FloorRegression, Regression, VetoStats


class TestRegressionRecords:
    @pytest.mark.parametrize(
        "record", [Regression(0, "emergency"), FloorRegression(3, "encoding")]
    )
    def test_is_frozen(self, record: Regression | FloorRegression) -> None:
        with pytest.raises(FrozenInstanceError):
            record.check = "other"  # ty: ignore[invalid-assignment]

    @pytest.mark.parametrize(
        ("record", "row"),
        [(Regression(1, "emergency"), 1), (FloorRegression(3, "x"), 3)],
    )
    def test_names_the_row(
        self, record: Regression | FloorRegression, row: int
    ) -> None:
        assert record.row == row

    def test_data_id_is_optional(self) -> None:
        assert Regression(1, "emergency").data_id is None

    def test_equal_when_fields_match(self) -> None:
        assert Regression(1, "emergency") == Regression(1, "emergency")


class TestVetoStats:
    @pytest.mark.parametrize("name", ["proposals", "vetoed_floor_unverifiable"])
    def test_starts_at_zero(self, name: str) -> None:
        assert VetoStats().as_dict()[name] == 0

    def test_keeps_the_positional_order(self) -> None:
        stats = VetoStats(1, 2, 3, 4, 5, 6, 7)
        assert (stats.vetoed_by_base, stats.vetoed_floor_unverifiable) == (6, 0)

    def test_overrode_base_counts_floor_and_overridden_minibatch_vetoes(self) -> None:
        stats = VetoStats(
            vetoed_subsample=5, vetoed_subsample_base_accepted=2, vetoed_floor=3
        )
        assert stats.overrode_base == 5

    def test_vetoed_by_guard_counts_both_scopes(self) -> None:
        stats = VetoStats(vetoed_subsample=2, vetoed_floor=3, vetoed_unverifiable=7)
        assert stats.vetoed_by_guard == 5

    @pytest.mark.parametrize(
        ("stats", "name"),
        [
            (VetoStats(checked=Counter(encoding=1, emergency=2)), "checked"),
            (VetoStats(regressed=Counter(encoding=1, emergency=2)), "regressed"),
        ],
    )
    def test_as_dict_sorts_counts_by_check(self, stats: VetoStats, name: str) -> None:
        assert list(stats.as_dict()[name]) == ["emergency", "encoding"]

    def test_as_dict_keys(self) -> None:
        assert set(VetoStats().as_dict()) == {
            "proposals",
            "accepted",
            "vetoed_by_guard",
            "vetoed_subsample",
            "vetoed_floor",
            "vetoed_unverifiable",
            "vetoed_floor_unverifiable",
            "vetoed_by_base",
            "vetoed_subsample_base_accepted",
            "overrode_base",
            "checked",
            "regressed",
        }
