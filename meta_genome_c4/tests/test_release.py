"""Pytest suite for sealed Continuous Meta-Genome c4 (D167-D170) Route-A Positive Graduation module."""
from scripts.verify_release import (
    verify_d167_87_odd_walsh_and_zero_crosstalk_suites,
    verify_sealed_c4_hashes_observer_and_d170_graduation_ledger,
)


def test_sealed_c4_hashes_observer_and_d170_graduation_ledger():
    res = verify_sealed_c4_hashes_observer_and_d170_graduation_ledger()
    assert res["observer"]["streams"] > 0
    assert res["observer"]["differences"] == 0
    assert res["d170_passed_gates"] == "43/58"
    assert res["memory_gates"] == "4/4"
    assert res["pvp_vs_tuned_pass"] is True
    assert res["d170_force_steps"] == 64546484
    assert res["reports_checked"] == 8


def test_d167_87_odd_walsh_and_zero_crosstalk_suites():
    res = verify_d167_87_odd_walsh_and_zero_crosstalk_suites()
    assert res["d167_assertions"] == 87
