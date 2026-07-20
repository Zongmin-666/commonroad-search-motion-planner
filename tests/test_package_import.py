"""Basic smoke tests for the project package."""


def test_project_package_can_be_imported() -> None:
    """Verify that the local project package can be imported."""
    import commonroad_search_planner

    assert commonroad_search_planner is not None


def test_project_version_is_defined() -> None:
    """Verify that the project exposes a version number."""
    import commonroad_search_planner

    assert commonroad_search_planner.__version__ == "0.1.0"


def test_commonroad_dependency_can_be_imported() -> None:
    """Verify that the CommonRoad dependency can be imported."""
    import commonroad

    assert commonroad is not None
