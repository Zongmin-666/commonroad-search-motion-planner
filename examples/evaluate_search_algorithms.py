"""Evaluate BFS, UCS, and A* across CommonRoad scenarios."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from commonroad_search_planner.evaluation.batch_evaluator import (
    SearchEvaluation,
    evaluate_scenario_directory,
    write_evaluation_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
)

CSV_OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
    / "search_algorithm_results.csv"
)

EXPANDED_NODES_FIGURE_PATH = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "expanded_nodes_by_scenario.png"
)

WEIGHTED_COST_FIGURE_PATH = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "weighted_cost_by_scenario.png"
)


def print_evaluation_table(
    evaluations: Sequence[SearchEvaluation],
) -> None:
    """Print evaluation results in a compact terminal table."""
    print("\nMulti-Scenario Search Evaluation")
    print("================================")

    header = (
        f"{'Scenario':<24}"
        f"{'Algorithm':<10}"
        f"{'Found':<8}"
        f"{'Lanelets':<10}"
        f"{'Cost':<12}"
        f"{'Expanded':<11}"
        f"{'Runtime ms':<12}"
    )

    print(header)
    print("-" * len(header))

    for evaluation in evaluations:
        cost_text = (
            "-"
            if evaluation.weighted_cost is None
            else f"{evaluation.weighted_cost:.2f}"
        )

        print(
            f"{evaluation.scenario_id:<24}"
            f"{evaluation.algorithm:<10}"
            f"{str(evaluation.route_found):<8}"
            f"{evaluation.lanelet_count:<10}"
            f"{cost_text:<12}"
            f"{evaluation.expanded_nodes:<11}"
            f"{evaluation.runtime_ms:<12.4f}"
        )


def save_grouped_metric_figure(
    evaluations: Sequence[SearchEvaluation],
    *,
    metric_name: str,
    y_label: str,
    title: str,
    output_path: Path,
) -> Path:
    """Save a grouped bar chart for one evaluation metric."""
    algorithms = ("BFS", "UCS", "A*")

    scenario_ids = tuple(
        dict.fromkeys(
            evaluation.scenario_id
            for evaluation in evaluations
        )
    )

    evaluation_lookup = {
        (
            evaluation.scenario_id,
            evaluation.algorithm,
        ): evaluation
        for evaluation in evaluations
    }

    x_positions = np.arange(len(scenario_ids))
    bar_width = 0.24

    figure, axis = plt.subplots(
        figsize=(max(9, len(scenario_ids) * 3), 6)
    )

    for algorithm_index, algorithm in enumerate(
        algorithms
    ):
        metric_values: list[float] = []

        for scenario_id in scenario_ids:
            evaluation = evaluation_lookup[
                (scenario_id, algorithm)
            ]

            metric_value = getattr(
                evaluation,
                metric_name,
            )

            metric_values.append(
                np.nan
                if metric_value is None
                else float(metric_value)
            )

        offset = (
            algorithm_index
            - (len(algorithms) - 1) / 2
        ) * bar_width

        axis.bar(
            x_positions + offset,
            metric_values,
            width=bar_width,
            label=algorithm,
        )

    axis.set_title(title)
    axis.set_xlabel("CommonRoad scenario")
    axis.set_ylabel(y_label)
    axis.set_xticks(x_positions)
    axis.set_xticklabels(
        scenario_ids,
        rotation=15,
        horizontalalignment="right",
    )
    axis.legend()
    axis.grid(
        axis="y",
        alpha=0.3,
    )

    figure.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return output_path.resolve()


def main() -> None:
    """Run the complete multi-scenario evaluation."""
    print(
        "Evaluating XML scenarios in: "
        f"{SCENARIO_DIRECTORY}"
    )

    evaluations = evaluate_scenario_directory(
        SCENARIO_DIRECTORY,
        lane_change_penalty=15.0,
    )

    print_evaluation_table(evaluations)

    csv_path = write_evaluation_csv(
        evaluations,
        CSV_OUTPUT_PATH,
    )

    expanded_nodes_path = save_grouped_metric_figure(
        evaluations,
        metric_name="expanded_nodes",
        y_label="Expanded nodes",
        title=(
            "Expanded Nodes by Search Algorithm "
            "and Scenario"
        ),
        output_path=EXPANDED_NODES_FIGURE_PATH,
    )

    weighted_cost_path = save_grouped_metric_figure(
        evaluations,
        metric_name="weighted_cost",
        y_label="Lanelet-level weighted cost",
        title=(
            "Weighted Route Cost by Search Algorithm "
            "and Scenario"
        ),
        output_path=WEIGHTED_COST_FIGURE_PATH,
    )

    print("\nSaved evaluation outputs")
    print("========================")
    print(f"CSV:            {csv_path}")
    print(f"Expanded nodes: {expanded_nodes_path}")
    print(f"Weighted cost:  {weighted_cost_path}")


if __name__ == "__main__":
    main()