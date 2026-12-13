"""Pytest suite for sealed Meta-Genome v3 (D123-D126) release module."""
from scripts.verify_release import (
    verify_d123_pvp_apoptosis_and_245k_byte_image_parity,
    verify_sealed_v3_hashes_and_observer,
)


def test_sealed_v3_hashes_and_64k_dual_state_observer():
    res = verify_sealed_v3_hashes_and_observer()
    assert "64119 action boundaries" in res["observer_stdout"]
    assert res["reports_checked"] == 6


def test_d123_pvp_taxes_apoptosis_and_245k_byte_images():
    res = verify_d123_pvp_apoptosis_and_245k_byte_image_parity()
    joined = "\n".join(res["d123_unit_tail"])
    assert "paired byte images 245295 x 964" in joined
    assert "PASS 16" in joined
