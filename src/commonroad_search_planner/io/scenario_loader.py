"""Utilities for loading and inspecting CommonRoad scenarios."""

from dataclasses import dataclass
from pathlib import Path

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.planning.planning_problem import PlanningProblemSet
from commonroad.scenario.scenario import Scenario


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    """Compact summary of a CommonRoad scenario."""

    scenario_id: str
    time_step_size: float
    number_of_lanelets: int
    number_of_dynamic_obstacles: int
    number_of_static_obstacles: int
    number_of_planning_problems: int


def load_scenario(
    scenario_path: str | Path,
) -> tuple[Scenario, PlanningProblemSet]:
    """Load a CommonRoad XML scenario and its planning problems.

    Args:
        scenario_path:
            Path to a CommonRoad XML scenario.

    Returns:
        A tuple containing the scenario and its planning-problem set.

    Raises:
        FileNotFoundError:
            If the scenario file does not exist.
        ValueError:
            If the supplied file is not an XML file.
    """
    path = Path(scenario_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Scenario file does not exist: {path}")

    if not path.is_file():
        raise FileNotFoundError(f"Scenario path is not a file: {path}")

    if path.suffix.lower() != ".xml":
        raise ValueError(
            f"Expected a CommonRoad XML file, received: {path.suffix or 'no suffix'}"
        )

    scenario, planning_problem_set = CommonRoadFileReader(
        filename_2020a=path
    ).open()

    return scenario, planning_problem_set


def summarize_scenario(
    scenario: Scenario,
    planning_problem_set: PlanningProblemSet,
) -> ScenarioSummary:
    """Create a compact summary of a loaded scenario."""
    return ScenarioSummary(
        scenario_id=str(scenario.scenario_id),
        time_step_size=float(scenario.dt),
        number_of_lanelets=len(scenario.lanelet_network.lanelets),
        number_of_dynamic_obstacles=len(scenario.dynamic_obstacles),
        number_of_static_obstacles=len(scenario.static_obstacles),
        number_of_planning_problems=len(
            planning_problem_set.planning_problem_dict
        ),
    )
