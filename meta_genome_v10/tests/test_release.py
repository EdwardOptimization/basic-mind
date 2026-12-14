"""Pytest suite for sealed Meta-Genome v10 (D151-D154) homeostatic forgetting, pain-bounded TD & 6-player PVP tuned-champion victory module."""
from scripts.verify_release import (
    verify_d151_116_unit_suites_and_d154_xor_readout,
    verify_sealed_v10_hashes_observer_and_d154_ledger,
)


def test_sealed_v10_hashes_observer_and_d154_diagnostic_ledger():
    res = verify_sealed_v10_hashes_observer_and_d154_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d154_passed_gates"] == "25/62"
    assert res["pvp_vs_tuned_pass"] is True
    assert res["d154_spot_positions"] == 79849728
    assert res["reports_checked"] == 7


def test_d151_116_unit_suites_and_d154_xor_readout():
    res = verify_d151_116_unit_suites_and_d154_xor_readout()
    assert res["d151_assertions"] == 116
    assert res["d154_world_check"].endswith("pass")
    assert res["d154_synthetic_readout"].startswith("PASS ")
