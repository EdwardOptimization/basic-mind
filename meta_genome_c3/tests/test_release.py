"""Pytest suite for sealed Continuous Meta-Genome c3 (D163-D166) spontaneous 2-cell continuous working-memory module."""
from scripts.verify_release import (
    verify_d163_70_four_way_walsh_and_delayed_memory_suites,
    verify_sealed_c3_hashes_observer_and_d166_ledger,
)


def test_sealed_c3_hashes_observer_and_d166_working_memory_ledger():
    res = verify_sealed_c3_hashes_observer_and_d166_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d166_passed_gates"] == "35/50"
    assert res["memory_gates"] == "4/4"
    assert res["d166_force_steps"] == 57516939
    assert res["reports_checked"] == 8


def test_d163_70_four_way_walsh_and_delayed_memory_suites():
    res = verify_d163_70_four_way_walsh_and_delayed_memory_suites()
    assert res["d163_assertions"] == 70
