"""Pytest suite for sealed Continuous Meta-Genome c6 (D175-D178) Route B->A Reforge Round 2 module."""
from scripts.verify_release import (
    verify_d175_122_isolated_directional_and_gauge_suites,
    verify_sealed_c6_hashes_observer_and_d178_gauge_ledger,
)


def test_sealed_c6_hashes_observer_and_d178_gauge_ledger():
    res = verify_sealed_c6_hashes_observer_and_d178_gauge_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d178_passed_gates"] == "50/68"
    assert res["pvp_vs_tuned_pass"] is True
    assert res["solo_servo_damage_saved_pass"] is True
    assert res["science_conjunction"] is False
    assert res["d178_force_steps"] == 70039072
    assert res["reports_checked"] == 10


def test_d175_122_isolated_directional_and_gauge_suites():
    res = verify_d175_122_isolated_directional_and_gauge_suites()
    assert res["d175_assertions"] == 122
