# CommonRoad Search-Based Motion Planner

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![CommonRoad](https://img.shields.io/badge/Framework-CommonRoad-4C8BF5)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![Status](https://img.shields.io/badge/status-prototype%20complete-brightgreen)

A search-based planning and path-tracking project for autonomous road vehicles
using the CommonRoad framework.

The project implements a complete prototype pipeline from CommonRoad scenario
loading and lanelet-level route search to continuous reference-path generation,
vehicle tracking, and lightweight trajectory safety validation.

## Overview

Motion planning is a central component of an autonomous-driving system.

Given an initial vehicle state, a road network, and a target region, a planner
must generate a route or trajectory that guides the vehicle safely toward its
goal.

This project investigates classical graph-search methods for lanelet-level
route planning and connects the resulting route to a simplified planning and
control pipeline.

The implemented pipeline includes:

- CommonRoad scenario and planning-problem parsing;
- lanelet-topology extraction;
- directed lanelet-graph construction;
- Breadth-First Search;
- Uniform-Cost Search;
- A* Search with a goal-distance heuristic;
- continuous reference-path generation;
- path smoothing and geometric analysis;
- Pure Pursuit path tracking;
- kinematic bicycle-model simulation;
- road-containment and approximate collision validation;
- result visualization and animated demonstrations.

## Planning and Control Pipeline

```text
CommonRoad Scenario
        |
        v
Scenario and Planning-Problem Parsing
        |
        v
Lanelet Topology Extraction
        |
        v
Lanelet Graph Construction
        |
        v
BFS / Uniform-Cost Search / A* Search
        |
        v
Lanelet-Route Reconstruction
        |
        v
Continuous Reference-Path Generation
        |
        v
Path Smoothing, Heading, and Curvature Analysis
        |
        v
Pure Pursuit Controller
        |
        v
Kinematic Bicycle Model
        |
        v
Trajectory Safety Validation
        |
        v
Evaluation, Visualization, and Animation
```

## Current Status

- [x] Python 3.10 development environment
- [x] CommonRoad installation
- [x] Professional Python repository structure
- [x] Scenario loading and visualization
- [x] Planning-problem parsing
- [x] Lanelet-topology extraction
- [x] Lanelet-graph construction
- [x] Breadth-First Search
- [x] Uniform-Cost Search
- [x] A* Search
- [x] Goal-distance heuristic
- [x] Weighted lanelet-transition costs
- [x] Search-algorithm comparison
- [x] Multi-scenario evaluation pipeline
- [x] Continuous reference-path generation
- [x] Reference-path smoothing
- [x] Heading and curvature analysis
- [x] Kinematic bicycle model
- [x] Pure Pursuit path tracking
- [x] Road-containment validation
- [x] Approximate obstacle-clearance validation
- [x] Tracking and safety visualizations
- [x] Animated vehicle-tracking demonstration
- [x] Unit and integration tests

## Search Algorithms

### Breadth-First Search

Breadth-First Search treats every graph transition equally and finds a route
with the minimum number of lanelet transitions.

### Uniform-Cost Search

Uniform-Cost Search minimizes the accumulated weighted route cost.

The current transition-cost model considers:

- target-lanelet centerline length;
- lane-following transitions;
- additional lane-change penalties.

### A* Search

A* combines accumulated route cost with a goal-directed heuristic:

```text
f(n) = g(n) + h(n)
```

where:

- `g(n)` is the accumulated transition cost;
- `h(n)` estimates the remaining distance to the goal;
- `f(n)` determines the search priority.

## Search Algorithm Comparison

The algorithms were evaluated on the
`USA_Peach-2_1_T-1` CommonRoad scenario.

| Algorithm | Lanelets | Weighted Cost | Expanded Nodes |
|-----------|---------:|--------------:|---------------:|
| BFS       | 10       | 142.10        | 26             |
| UCS       | 10       | 136.01        | 28             |
| A*        | 10       | 136.01        | 27             |

BFS minimized the number of graph transitions but returned a route with a
higher weighted cost.

UCS and A* found the same minimum-cost route. A* used its goal-distance
heuristic to reach the solution while expanding one fewer node than UCS.

![Search algorithm comparison](results/figures/search_algorithm_comparison.png)

## Continuous Reference Path

The lanelet sequence returned by A* is converted into a continuous
two-dimensional reference path.

The reference-path pipeline performs:

- lanelet-centerline extraction;
- consecutive centerline concatenation;
- duplicate-point removal;
- lane-change transition generation;
- approximately uniform spatial resampling;
- path smoothing;
- heading calculation;
- curvature calculation.

## Reference-Path Geometry

| Metric | Result |
|--------|-------:|
| Smoothed path length | 94.17 m |
| Maximum absolute curvature | 0.1745 1/m |
| Estimated minimum turning radius | 5.73 m |

![Smoothed reference path](results/figures/astar_smoothed_reference_path.png)

The heading and curvature profiles provide geometric information required by
the downstream tracking controller.

![Path heading profile](results/figures/astar_path_heading.png)

![Path curvature profile](results/figures/astar_path_curvature.png)

## Pure Pursuit Path Tracking

The smoothed reference path is tracked using a Pure Pursuit lateral controller
and a proportional longitudinal-speed controller.

Vehicle motion is simulated using a kinematic bicycle model.

| Metric | Result |
|--------|-------:|
| Goal reached | Yes |
| Mean tracking error | 0.26 m |
| Maximum tracking error | 0.54 m |
| Target speed | 3.0 m/s |
| Maximum steering limit | 35 degrees |

![Pure Pursuit tracking](results/figures/pure_pursuit_tracking.png)

Additional tracking outputs include:

- lateral tracking error over time;
- vehicle speed over time;
- steering angle over time.

## Trajectory Safety Validation

The simulated trajectory is evaluated using a lightweight validation layer.

The current validation checks:

- whether the simulated vehicle center remains inside the lanelet network;
- approximate clearance to static and dynamic obstacles;
- approximate collision overlap using conservative bounding circles.

| Metric | Result |
|--------|-------:|
| Off-road samples | 0 |
| Approximate collision samples | 0 |
| Minimum obstacle clearance | 3.70 m |

![Trajectory safety validation](results/figures/trajectory_safety_overview.png)

The collision check is intended for lightweight validation and does not
replace exact polygon-based collision checking.

## Animated Demonstration

The GIF demonstrates the complete planning and tracking pipeline.

It displays:

- the smoothed reference path;
- the simulated ego vehicle;
- vehicle orientation;
- the driven trajectory;
- the Pure Pursuit lookahead target;
- current speed;
- steering angle;
- tracking error;
- nearest-obstacle clearance;
- safety status.

![Pure Pursuit tracking animation](results/animations/pure_pursuit_tracking.gif)

## Multi-Scenario Evaluation

The evaluation pipeline automatically processes CommonRoad XML files in
`data/scenarios`.

For each scenario and search algorithm, it records:

- route availability;
- route lanelet count;
- weighted route cost;
- expanded nodes;
- visited nodes;
- search runtime.

The current batch contains:

- `USA_Peach-2_1_T-1`;
- `USA_Lanker-1_1_T-1`;
- `ZAM_Tutorial-1_1_T-1`.

`USA_Peach-2_1_T-1` is the primary non-trivial evaluation scenario.

`ZAM_Tutorial-1_1_T-1` is retained as an edge case in which the initial
lanelet already intersects the goal region.

Evaluation outputs:

- `results/evaluation/search_algorithm_results.csv`;
- `results/figures/expanded_nodes_by_scenario.png`;
- `results/figures/weighted_cost_by_scenario.png`.

Additional non-trivial scenarios can be added to `data/scenarios` without
changing the evaluation code.

## Repository Structure

```text
commonroad-search-motion-planner/
├── data/
│   └── scenarios/                         # Demonstration scenarios
├── docs/                                  # Technical documentation
├── examples/                              # Runnable pipeline examples
├── experiments/                           # Experiment scripts
├── results/
│   ├── animations/                        # Generated GIF demonstrations
│   ├── evaluation/                        # CSV evaluation results
│   └── figures/                           # Generated plots and figures
├── src/
│   └── commonroad_search_planner/
│       ├── control/                       # Vehicle model and controllers
│       ├── evaluation/                    # Batch evaluation utilities
│       ├── graph/                         # Lanelet graph construction
│       ├── io/                            # Scenario and problem parsing
│       ├── reference_path/                # Path generation and geometry
│       ├── safety/                        # Trajectory validation
│       ├── search/                        # BFS, UCS, and A*
│       ├── visualization/                 # Static plots and animation
│       └── __init__.py
├── tests/                                 # Unit and integration tests
├── .gitignore
├── pyproject.toml
└── README.md
```

## Installation

### Prerequisites

- Ubuntu or WSL2;
- Conda or Miniconda;
- Python 3.10;
- Git.

### Development Setup

Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd commonroad-search-motion-planner
```

Create and activate a Conda environment:

```bash
conda create -n commonroad python=3.10 -y
conda activate commonroad
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Verify the installation:

```bash
python -c "import commonroad; import commonroad_search_planner"
```

Run the quality checks:

```bash
ruff check .
pytest -q
```

## Usage

The following commands should be executed from the repository root.

### Visualize a CommonRoad scenario

```bash
MPLBACKEND=Agg python -u examples/visualize_scenario.py
```

### Compare BFS and UCS

```bash
python examples/compare_bfs_ucs.py
```

### Compare BFS, UCS, and A*

```bash
python examples/compare_bfs_ucs_astar.py
```

### Generate the search comparison figure

```bash
MPLBACKEND=Agg python -u examples/visualize_search_comparison.py
```

### Run multi-scenario evaluation

```bash
MPLBACKEND=Agg python -u examples/evaluate_search_algorithms.py
```

### Generate a continuous A* reference path

```bash
MPLBACKEND=Agg python -u examples/generate_astar_reference_path.py
```

### Analyse path heading and curvature

```bash
MPLBACKEND=Agg python -u examples/analyze_astar_path_geometry.py
```

### Run Pure Pursuit tracking

```bash
MPLBACKEND=Agg python -u examples/simulate_pure_pursuit_tracking.py
```

### Validate trajectory safety

```bash
MPLBACKEND=Agg python -u examples/validate_pure_pursuit_trajectory.py
```

### Generate the tracking GIF

```bash
MPLBACKEND=Agg python -u examples/create_pure_pursuit_animation.py
```

## Testing

Run all unit and integration tests:

```bash
pytest -q
```

Run static code checks:

```bash
ruff check .
```

Only format files related to the current change. Avoid formatting the whole
repository unintentionally.

Example:

```bash
ruff format \
  src/commonroad_search_planner/control \
  tests/test_vehicle_tracking.py
```

## Current Limitations

- Route search operates at the lanelet level.
- Dynamic obstacles are not included in the search cost.
- The planner does not perform online dynamic replanning.
- Reference-path smoothing is geometric and does not explicitly optimize
  comfort or vehicle-dynamics constraints.
- Pure Pursuit is a path-tracking controller and does not perform obstacle
  avoidance.
- Collision validation uses conservative bounding-circle approximations.
- The kinematic bicycle model does not represent tire forces, vehicle roll, or
  high-speed dynamics.
- Detailed planning and tracking results are currently demonstrated on one
  primary non-trivial scenario.
- The multi-scenario dataset will be expanded in a future evaluation update.

## Future Development

Potential extensions include:

- exact polygon-based collision checking;
- curvature-aware speed planning;
- dynamic-obstacle prediction;
- online route and trajectory replanning;
- model predictive control;
- motion-primitive-based state-space search;
- larger CommonRoad benchmark evaluation;
- automated continuous integration;
- integration with CommonRoad Drivability Checker;
- integration with CARLA or ROS 2.

## Data

Large CommonRoad datasets are not stored in this repository.

Only small scenarios required for testing and demonstration are included.
External datasets must be obtained from their official sources and remain
subject to their original licenses and terms of use.

## Personal Contributions

The project includes independent implementations and integration of:

- BFS, Uniform-Cost Search, and A*;
- custom route-cost and heuristic functions;
- lanelet-graph construction;
- continuous reference-path generation;
- path smoothing and geometric analysis;
- kinematic bicycle simulation;
- Pure Pursuit tracking;
- lightweight trajectory safety validation;
- evaluation pipelines;
- result visualization;
- automated tests;
- technical documentation.

## Acknowledgements

This project uses CommonRoad-IO for scenario representation, file input/output,
and visualization.

The project structure and planning workflow are inspired by the official
CommonRoad documentation and tutorials.

Third-party software and scenario data remain subject to their original
licenses and terms of use.

- CommonRoad: https://commonroad.in.tum.de/
- CommonRoad-IO: https://github.com/CommonRoad/commonroad-io

## Author

**Zongmin Yu**

Master's student in Transportation Planning and Operations at Technische
Universität Berlin.

## License

A project license will be selected before the first public release.