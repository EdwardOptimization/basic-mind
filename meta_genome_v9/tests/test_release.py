"""Pytest suite for sealed Meta-Genome v9 (D147-D150) shared-trunk context residual, 0/64 zero-mask reversal & dual-arena nosynapse/singlespine victory module."""
from scripts.verify_release import (
    verify_d147_98_unit_suites_and_d150_xor_readout,
    verify_sealed_v9_hashes_observer_and_d150_ledger,
)


def test_sealed_v9_hashes_observer_and_d150_diagnostic_ledger():
    res = verify_sealed_v9_hashes_observer_and_d150_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d150_passed_gates"] == "35/54"
    assert res["d150_spot_positions"] == 63366912
    assert res["reports_checked"] == 7


def test_d147_98_unit_suites_and_d150_xor_readout():
    res = verify_d147_98_unit_suites_and_d150_xor_readout()
    assert res["d147_assertions"] == 98
    assert res["d150_world_check"].endswith("pass")
    assert res["d150_synthetic_readout"].startswith("PASS ")
