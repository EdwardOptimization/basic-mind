"""Deterministic pytest verification suite for `lifelong-plasticity-adapt`."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_release import (
    verify_ast_and_line_budget,
    verify_ban3_provenance,
    verify_env_sleep_and_conjugation,
    verify_figures_and_docs,
    verify_json_summary_exact,
)


def test_ast_anti_crutch_bans_and_line_budget() -> None:
    verify_ast_and_line_budget()


def test_ban3_checkpoint_provenance_and_sha256() -> None:
    verify_ban3_provenance()


def test_five_seed_json_summary_exact() -> None:
    verify_json_summary_exact()


def test_env_sleep_zero_cache_and_exact_conjugation() -> None:
    verify_env_sleep_and_conjugation()


def test_figures_and_docs_present() -> None:
    verify_figures_and_docs()
