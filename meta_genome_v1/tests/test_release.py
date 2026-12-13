"""Pytest suite for sealed Meta-Genome v1 (D113-D118) release module."""
from scripts.verify_release import (
    verify_sealed_hashes_and_observer,
    verify_two_step_holdout_cross_witness_parity,
)


def test_sealed_genome_hashes_and_observer_selftest():
    res = verify_sealed_hashes_and_observer()
    assert "verified 3072 observations" in res["observer_stdout"]
    assert res["reports_checked"] == 7


def test_two_step_holdout_bit_exact_witness_parity_and_causal_ablations():
    res = verify_two_step_holdout_cross_witness_parity(worlds_per_rep=8)
    assert res["fields_bit_exact"] > 800_000
    assert res["mean_v1_net_per_trial"] > res["mean_noelig_net_per_trial"] + 5.0
