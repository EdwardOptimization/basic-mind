"""Pytest suite for sealed Meta-Genome v7 (D139-D142) zero-spill dendritic & evolutionary-shutdown diagnostic module."""
from scripts.verify_release import (
    verify_d139_50_unit_suites_and_synthetic_xor_readout,
    verify_sealed_v7_hashes_observer_and_d142_ledger,
)


def test_sealed_v7_hashes_observer_and_d142_diagnostic_ledger():
    res = verify_sealed_v7_hashes_observer_and_d142_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d142_passed_gates"] == "14/48"
    assert res["d142_spot_positions"] == 51004800
    assert res["reports_checked"] == 6


def test_d139_50_unit_suites_and_synthetic_xor_readout():
    res = verify_d139_50_unit_suites_and_synthetic_xor_readout()
    assert res["d139_assertions"] == 50
