"""Pytest suite for sealed Meta-Genome v2 (D119-D122) release module."""
from scripts.verify_release import (
    verify_d119_cpp_register_and_death_primitives,
    verify_sealed_v2_hashes_and_observer,
)


def test_sealed_v2_hashes_and_dual_interpreter_observer():
    res = verify_sealed_v2_hashes_and_observer()
    assert res["lineages_verified"] == 16
    assert "36864 ticks 16 seeds" in res["observer_stdout"]


def test_d119_metabolic_death_lookahead_and_98k_register_parity():
    res = verify_d119_cpp_register_and_death_primitives()
    joined = "\n".join(res["d119_primitive_tests"])
    assert "sizeof Brain 964 Gene 304 Pool payload 464" in joined
    assert "synthetic scalar parity 98304 moves" in joined
