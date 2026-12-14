"""Pytest suite for sealed Continuous Meta-Genome c5 (D171-D174) Route B->A Mixed-Actuator Gauge-Invariance Reforge module."""
from scripts.verify_release import (
    verify_d171_102_gauge_invariant_and_mixed_actuator_suites,
    verify_sealed_c5_hashes_observer_and_d174_gauge_ledger,
)


def test_sealed_c5_hashes_observer_and_d174_gauge_ledger():
    res = verify_sealed_c5_hashes_observer_and_d174_gauge_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d174_passed_gates"] == "47/68"
    assert res["pvp_vs_tuned_pass"] is True
    assert res["gauge_servo_wrong_way_pass"] is True
    assert res["science_conjunction"] is False
    assert res["d174_force_steps"] == 72006508
    assert res["reports_checked"] == 8


def test_d171_102_gauge_invariant_and_mixed_actuator_suites():
    res = verify_d171_102_gauge_invariant_and_mixed_actuator_suites()
    assert res["d171_assertions"] == 102
