"""Tests for the CommonRoad scenario-loading utilities."""

from pathlib import Path

import pytest

from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
    summarize_scenario,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "ZAM_Tutorial-1_1_T-1.xml"
)


def test_official_tutorial_scenario_can_be_loaded() -> None:
    """The official tutorial XML scenario should load successfully."""
    scenario, planning_problem_set = load_scenario(
        SAMPLE_SCENARIO_PATH
    )

    summary = summarize_scenario(
        scenario,
        planning_problem_set,
    )

    assert summary.number_of_lanelets > 0
    assert summary.number_of_planning_problems > 0
    assert summary.time_step_size > 0.0


def test_missing_scenario_raises_file_not_found_error(
    tmp_path: Path,
) -> None:
    """A missing scenario file should produce a clear error."""
    missing_path = tmp_path / "missing_scenario.xml"

    with pytest.raises(FileNotFoundError):
        load_scenario(missing_path)


def test_non_xml_file_raises_value_error(
    tmp_path: Path,
) -> None:
    """A file with the wrong suffix should be rejected."""
    invalid_path = tmp_path / "scenario.txt"
    invalid_path.write_text(
        "not a CommonRoad scenario",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_scenario(invalid_path)
