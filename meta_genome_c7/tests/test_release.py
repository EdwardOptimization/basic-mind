"""Pytest suite for sealed Continuous Meta-Genome c7 (D179-D182) Route B->A Regraduation Milestone module."""
from scripts.verify_release import (
    verify_d179_133_regraduation_primitives_and_gauge_suites,
    verify_sealed_c7_hashes_observer_and_d182_regraduation_ledger,
)


def test_sealed_c7_hashes_observer_and_d182_regraduation_ledger():
    res = verify_sealed_c7_hashes_observer_and_d182_regraduation_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d182_passed_gates"] == "49/68"
    assert res["regraduation_conjunction"] is True
    assert res["required_20_of_20_16x16_sweep"] is True
    assert res["d182_force_steps"] == 75698684
    assert res["reports_checked"] == 10


def test_d179_133_regraduation_primitives_and_gauge_suites():
    res = verify_d179_133_regraduation_primitives_and_gauge_suites()
    assert res["d179_assertions"] == 133
