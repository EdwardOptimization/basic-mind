"""Pytest suite for sealed Continuous Meta-Genome c8 (D183-D186) Second Route B->A Reforge Diagnostic Milestone module."""
from scripts.verify_release import (
    verify_d183_158_anticipatory_prebrake_and_coupled_slider_suites,
    verify_sealed_c8_hashes_observer_and_d186_prebrake_ledger,
)


def test_sealed_c8_hashes_observer_and_d186_prebrake_ledger():
    res = verify_sealed_c8_hashes_observer_and_d186_prebrake_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d186_passed_gates"] == "55/72"
    assert res["required_gates_passed"] == "26/27"
    assert res["regraduation_conjunction"] is False
    assert res["prebrake_and_pain_6_of_6_16x16_sweep"] is True
    assert res["d186_force_steps"] == 74772908
    assert res["reports_checked"] == 11


def test_d183_158_anticipatory_prebrake_and_coupled_slider_suites():
    res = verify_d183_158_anticipatory_prebrake_and_coupled_slider_suites()
    assert res["d183_assertions"] == 158
