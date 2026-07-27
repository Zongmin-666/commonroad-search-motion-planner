# CommonRoad Search-Based Motion Planner

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![CommonRoad](https://img.shields.io/badge/Framework-CommonRoad-4C8BF5)
![Status](https://img.shields.io/badge/status-in%20development-orange)

A search-based motion-planning project for autonomous road vehicles using the
CommonRoad framework.

The project provides a structured implementation of classical graph-search
algorithms and motion-primitive-based planning methods. It begins with
lanelet-level route planning and will progressively extend to collision-aware
vehicle trajectory planning.

## Overview

Motion planning is a central component of an autonomous-driving system.

Given an initial vehicle state, a road network, surrounding obstacles, and a
target region, the planner must find a safe and feasible route or trajectory
from the initial state to the goal.

This project studies how classical search algorithms can be applied to
CommonRoad planning problems. The planned implementations include:

- Breadth-First Search;
- Uniform-Cost Search;
- A* Search;
- custom heuristic functions;
- motion-primitive-based state expansion;
- collision and goal checking;
- benchmark evaluation and visualization.

## Project Objectives

The main objectives are to:

- load and visualize CommonRoad scenarios;
- parse initial vehicle states, goal regions, lanelets, and obstacles;
- construct a searchable lanelet-connectivity graph;
- implement BFS, Uniform-Cost Search, and A* Search;
- design and evaluate custom A* heuristic functions;
- extend lanelet-level search to vehicle motion primitives;
- perform collision and goal-reachability checks;
- benchmark planning performance across multiple scenarios;
- visualize planned routes, trajectories, and search behavior.

## Planning Pipeline

```text
CommonRoad Scenario
        |
        v
Scenario and Planning-Problem Parser
        |
        v
Lanelet Graph or Vehicle State Space
        |
        v
BFS, Uniform-Cost Search, or A* Search
        |
        v
Collision and Goal Validation
        |
        v
Route or Trajectory Reconstruction
        |
        v
Evaluation and Visualization
```

## Current Status

The project is currently under active development.

- [x] Python 3.10 development environment
- [x] CommonRoad installation
- [x] Professional repository structure
- [x] Scenario loading and visualization
- [x] Planning-problem parsing
- [x] Lanelet-graph extraction
- [x] Breadth-First Search
- [x] Uniform-Cost Search
- [x] A* Search
- [x] Custom heuristic functions
- [ ] Motion-primitive integration
- [ ] Collision checking
- [ ] Benchmark experiments
- [ ] Planning animation and final demonstration

## Search Algorithm Comparison

The implemented search algorithms were evaluated on the
`USA_Peach-2_1_T-1` CommonRoad scenario.

| Algorithm | Lanelets | Weighted Cost | Expanded Nodes |
|-----------|---------:|--------------:|---------------:|
| BFS       | 10       | 142.10        | 26             |
| UCS       | 10       | 136.01        | 28             |
| A*        | 10       | 136.01        | 27             |

BFS minimizes the number of graph transitions, whereas UCS and
A* minimize the defined lanelet-level weighted cost. A* found the
same minimum-cost route as UCS while expanding one fewer node.

![Search algorithm comparison](results/figures/search_algorithm_comparison.png)


## Repository Structure

```text
commonroad-search-motion-planner/
├── data/
│   └── scenarios/                 # Small demonstration scenarios
├── demo/                          # Selected GIFs and videos
├── docs/                          # Technical documentation
├── examples/                      # Runnable usage examples
├── experiments/                   # Benchmark scripts
├── results/
│   └── figures/                   # Selected plots and figures
├── src/
│   └── commonroad_search_planner/
│       └── __init__.py            # Main Python package
├── tests/                         # Unit and integration tests
├── .gitignore
├── pyproject.toml
└── README.md
```

Additional modules will be added as the corresponding development milestones
are implemented.

## Installation

### Prerequisites

- Ubuntu or WSL2
- Conda or Miniconda
- Python 3.10
- Git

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

Install the project and its development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Verify the installation:

```bash
python -c "import commonroad; import commonroad_search_planner"
```

## Planned Usage

The first runnable example will load and visualize a CommonRoad XML scenario.

The planned command is:

```bash
python examples/visualize_scenario.py \
    --scenario data/scenarios/example.xml
```

This script will be introduced in the first implementation milestone.

## Planned Algorithms

### Breadth-First Search

Breadth-First Search will serve as the first baseline. It will demonstrate:

- search-node expansion;
- parent-node tracking;
- goal checking;
- route reconstruction.

### Uniform-Cost Search

Uniform-Cost Search will account for non-uniform transition costs, such as:

- traveled distance;
- motion duration;
- steering effort;
- lane-change penalties.

### A* Search

A* Search will combine accumulated path cost with a goal-directed heuristic.

Planned heuristic components include:

- Euclidean distance to the goal region;
- orientation difference;
- lanelet distance to the target;
- deviation from a reference route;
- obstacle-proximity penalties.

## Evaluation

The planners will be evaluated using:

- planning success rate;
- computation time;
- number of expanded search nodes;
- route or trajectory length;
- minimum obstacle distance;
- goal-reaching accuracy;
- collision-free completion rate.

All reported values will be generated by reproducible experiment scripts.

## Development Roadmap

### Milestone 1 — Scenario Understanding

- Load a CommonRoad XML scenario
- Visualize the road network and obstacles
- Extract the initial state and goal region

### Milestone 2 — Lanelet-Level Search

- Construct a lanelet adjacency graph
- Implement BFS and A*
- Visualize the selected lanelet route

### Milestone 3 — Motion-Primitive Planning

- Load or define vehicle motion primitives
- Expand vehicle states
- Reconstruct continuous trajectories

### Milestone 4 — Safety and Evaluation

- Add collision checking
- Add road-boundary and goal checks
- Run benchmark experiments

### Milestone 5 — Portfolio Release

- Produce demonstration GIFs
- Document experimental results
- Add continuous integration
- Publish the first stable release

## Data

Large CommonRoad datasets are not stored in this repository.

Only small scenarios required for testing and demonstration will be included.
External datasets must be obtained from their official sources and remain
subject to their original licenses and terms of use.

## Personal Contributions

The planned personal contributions of this project include:

- independent implementations of BFS, Uniform-Cost Search, and A*;
- custom heuristic and cost-function design;
- lanelet-graph construction;
- benchmark and evaluation pipelines;
- result visualization;
- automated tests and technical documentation.

## Acknowledgements

This project uses CommonRoad-IO for scenario representation, file input/output,
and visualization.

The overall search-planning workflow is inspired by the official CommonRoad
motion-planning tutorials. Third-party software remains subject to its original
license.

- CommonRoad: https://commonroad.in.tum.de/
- CommonRoad-IO: https://github.com/CommonRoad/commonroad-io

## Author

**Zongmin Yu**

Master's student in Transportation Planning and Operations at Technische
Universität Berlin.

## License

A project license will be selected before the first public release.
