"""Pytest suite for sealed Continuous Meta-Genome c9 (D187-D190) Second Route B->A Regraduation 27/27 Clean-Sweep Milestone module."""
from scripts.verify_release import (
    verify_d187_170_mechanical_impact_specificity_and_coupled_slider_suites,
    verify_sealed_c9_hashes_observer_and_d190_regraduation_ledger,
)


def test_sealed_c9_hashes_observer_and_d190_regraduation_ledger():
    res = verify_sealed_c9_hashes_observer_and_d190_regraduation_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d190_passed_gates"] == "56/72"
    assert res["required_gates_passed"] == "27/27"
    assert res["regraduation_conjunction"] is True
    assert res["pvp_tuned_win"] is True
    assert res["d190_force_steps"] == 72831990
    assert res["reports_checked"] == 11


def test_d187_170_mechanical_impact_specificity_and_coupled_slider_suites():
    res = verify_d187_170_mechanical_impact_specificity_and_coupled_slider_suites()
    assert res["d187_assertions"] == 170
