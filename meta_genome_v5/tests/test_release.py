"""Pytest suite for sealed Meta-Genome v5 (D131-D134) chemical synaptogenesis release module."""
from scripts.verify_release import (
    verify_d131_synapse_31_unit_suites_and_148k_paired_stress,
    verify_sealed_v5_hashes_observer_and_d134_ledger,
)


def test_sealed_v5_hashes_observer_graph_and_d134_ledger():
    res = verify_sealed_v5_hashes_observer_and_d134_ledger()
    assert res["observer"]["cases"] == 128
    assert res["observer"]["differences"] == 0
    assert res["observer"]["connections"] > 0
    assert res["d134_case1_multihop"] > 0
    assert res["d134_passed_gates"] == "23/30"
    assert res["reports_checked"] == 6


def test_d131_synapse_31_unit_suites_and_148k_paired_stress():
    res = verify_d131_synapse_31_unit_suites_and_148k_paired_stress()
    assert res["d131_ok_suites"] == 31
    assert "exact ticks 148180" in res["paired_stress"]
