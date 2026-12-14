"""Pytest suite for sealed Meta-Genome v8 (D143-D146) plastic combinatorial context, physical TD & dual-recycling diagnostic module."""
from scripts.verify_release import (
    verify_d143_62_unit_suites_and_d146_xor_readout,
    verify_sealed_v8_hashes_observer_and_d146_ledger,
)


def test_sealed_v8_hashes_observer_and_d146_diagnostic_ledger():
    res = verify_sealed_v8_hashes_observer_and_d146_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d146_passed_gates"] == "16/50"
    assert res["d146_spot_positions"] == 55125504
    assert res["reports_checked"] == 7


def test_d143_62_unit_suites_and_d146_xor_readout():
    res = verify_d143_62_unit_suites_and_d146_xor_readout()
    assert res["d143_assertions"] == 62
    assert res["d146_world_check"].endswith("pass")
    assert res["d146_synthetic_readout"].startswith("PASS ")
