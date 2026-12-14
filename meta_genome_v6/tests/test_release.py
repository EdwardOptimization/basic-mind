"""Pytest suite for sealed Meta-Genome v6 (D135-D138) GRN persistence vs. retrieval diagnostic module."""
from scripts.verify_release import (
    verify_d135_grn_31_unit_suites_and_revisit_parity,
    verify_sealed_v6_hashes_observer_and_d138_ledger,
)


def test_sealed_v6_hashes_observer_and_d138_diagnostic_ledger():
    res = verify_sealed_v6_hashes_observer_and_d138_ledger()
    assert res["observer"]["cases"] == 128
    assert res["observer"]["differences"] == 0
    assert res["observer"]["differentiated"] > 0
    assert res["observer"]["source_over20"] > 0
    assert res["d138_verified_gates"] == "22/48"
    assert res["reports_checked"] == 6


def test_d135_grn_31_unit_suites_and_revisit_parity():
    res = verify_d135_grn_31_unit_suites_and_revisit_parity()
    assert res["d135_ok_suites"] == 31
