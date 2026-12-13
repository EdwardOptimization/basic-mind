"""Pytest suite for sealed Meta-Genome v4 (D127-D130) zygote multicellularity release module."""
from scripts.verify_release import (
    verify_d127_zygote_22_unit_suites,
    verify_sealed_v4_hashes_observer_and_d130_ledger,
)


def test_sealed_v4_hashes_131k_observer_and_d130_ledger():
    res = verify_sealed_v4_hashes_observer_and_d130_ledger()
    assert res["observer"]["cases"] == 128
    assert res["observer"]["ticks"] == 131072
    assert res["observer"]["differences"] == 0
    assert res["d130_paired_tests"] == "18/22"
    assert res["reports_checked"] == 6


def test_d127_zygote_22_unit_suites():
    res = verify_d127_zygote_22_unit_suites()
    assert res["d127_ok_suites"] == 22
    assert res["layout"] == "bytes 304 2040 40 44"
