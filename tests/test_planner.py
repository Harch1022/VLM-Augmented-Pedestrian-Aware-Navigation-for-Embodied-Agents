"""Tests for Stage 8 dynamic costmap and A* planning."""

import importlib.util
import math
from pathlib import Path

from planning.astar import (
    astar_plan,
    find_nearest_free_cell,
    find_nearest_free_goal,
    label_free_space_components,
)
from planning.costmap import GridCostmap, GridPoint, StaticObstacle, WorldPoint


def make_costmap() -> GridCostmap:
    """Create a small empty costmap for planner tests."""
    return GridCostmap(
        width_cells=10,
        height_cells=10,
        resolution_meters=1.0,
        origin_x=0.0,
        origin_y=0.0,
    )


def test_astar_finds_path_without_obstacles() -> None:
    """A* should find a path on an empty map."""
    costmap = make_costmap()

    result = astar_plan(costmap, GridPoint(0, 0), GridPoint(5, 5), allow_diagonal=True)

    assert result.success
    assert result.path[0] == GridPoint(0, 0)
    assert result.path[-1] == GridPoint(5, 5)


def test_astar_routes_around_obstacle() -> None:
    """A* should route around a blocking obstacle with a gap."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=4.0, x_max=4.0, y_min=0.0, y_max=7.0))

    result = astar_plan(costmap, GridPoint(0, 0), GridPoint(5, 5), allow_diagonal=False)

    assert result.success
    assert all(point.col != 4 or point.row > 7 for point in result.path)


def test_astar_returns_failure_when_goal_unreachable() -> None:
    """A* should return a failure result instead of raising when no path exists."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=1.0, x_max=8.0, y_min=1.0, y_max=8.0))

    result = astar_plan(costmap, GridPoint(0, 0), GridPoint(5, 5), allow_diagonal=False)

    assert not result.success
    assert result.path == []


def test_astar_does_not_cross_hard_pedestrian_obstacle() -> None:
    """Hard pedestrian risk inflation should create non-traversable cells."""
    costmap = make_costmap()
    costmap.add_pedestrian_risk(WorldPoint(4.0, 4.0), radius_meters=1.5, hard_obstacle=True)

    result = astar_plan(costmap, GridPoint(0, 0), GridPoint(8, 8), allow_diagonal=False)

    assert result.success
    assert all(costmap.is_traversable(point) for point in result.path)


def test_astar_fails_when_start_in_obstacle() -> None:
    """A* should fail cleanly when start is in an obstacle."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.0))

    result = astar_plan(costmap, GridPoint(0, 0), GridPoint(5, 5), allow_diagonal=False)

    assert not result.success
    assert result.message == "start is not traversable"


def test_astar_fails_when_goal_in_obstacle() -> None:
    """A* should fail cleanly when goal is in an obstacle."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=5.0, x_max=5.0, y_min=5.0, y_max=5.0))

    result = astar_plan(costmap, GridPoint(0, 0), GridPoint(5, 5), allow_diagonal=False)

    assert not result.success
    assert result.message == "goal is not traversable"


def test_find_nearest_free_goal_when_goal_blocked() -> None:
    """Alternative goal search should return a nearby traversable cell."""
    costmap = make_costmap()
    blocked_goal = GridPoint(5, 5)
    costmap.add_static_obstacle(StaticObstacle(x_min=5.0, x_max=5.0, y_min=5.0, y_max=5.0))

    adjusted_goal = find_nearest_free_goal(
        costmap=costmap,
        original_goal=blocked_goal,
        max_search_radius=2,
    )

    assert adjusted_goal is not None
    assert adjusted_goal != blocked_goal
    assert costmap.is_traversable(adjusted_goal)


def test_find_nearest_free_goal_returns_none_when_area_blocked() -> None:
    """Alternative goal search should fail cleanly if no nearby free cell exists."""
    costmap = make_costmap()
    blocked_goal = GridPoint(5, 5)
    costmap.add_static_obstacle(StaticObstacle(x_min=4.0, x_max=6.0, y_min=4.0, y_max=6.0))

    adjusted_goal = find_nearest_free_goal(
        costmap=costmap,
        original_goal=blocked_goal,
        max_search_radius=1,
    )

    assert adjusted_goal is None


def test_find_nearest_free_cell_when_start_blocked() -> None:
    """Start adjustment should return a nearby traversable cell."""
    costmap = make_costmap()
    blocked_start = GridPoint(0, 0)
    costmap.add_static_obstacle(StaticObstacle(x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.0))

    adjusted_start = find_nearest_free_cell(
        costmap=costmap,
        target_cell=blocked_start,
        max_search_radius=2,
    )

    assert adjusted_start is not None
    assert adjusted_start != blocked_start
    assert costmap.is_traversable(adjusted_start)


def test_find_nearest_free_cell_returns_none_when_start_area_blocked() -> None:
    """Start adjustment should fail cleanly if no nearby free cell exists."""
    costmap = make_costmap()
    blocked_start = GridPoint(1, 1)
    costmap.add_static_obstacle(StaticObstacle(x_min=0.0, x_max=2.0, y_min=0.0, y_max=2.0))

    adjusted_start = find_nearest_free_cell(
        costmap=costmap,
        target_cell=blocked_start,
        max_search_radius=1,
    )

    assert adjusted_start is None


def test_no_free_start_nearby_message_is_preserved() -> None:
    """Planning script should expose no_free_start_nearby as a distinct safe failure."""
    run_planning = load_run_planning_module()

    planner_message = run_planning.resolve_planner_message(
        plan_message="no_free_start_nearby",
        path_found=False,
        collision_flag=False,
        start_in_obstacle=True,
        goal_in_obstacle=False,
    )
    final_action = run_planning.resolve_final_action(
        risk_level="high",
        safe_path_flag=False,
        planner_message=planner_message,
    )

    assert planner_message == "no_free_start_nearby"
    assert final_action == "stop_or_wait"


def test_start_and_goal_adjustment_can_replan() -> None:
    """Planner helpers should support adjusting both blocked start and blocked goal."""
    costmap = make_costmap()
    run_planning = load_run_planning_module()
    original_start = GridPoint(0, 0)
    original_goal = GridPoint(8, 8)
    costmap.add_static_obstacle(StaticObstacle(x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.0))
    costmap.add_static_obstacle(StaticObstacle(x_min=8.0, x_max=8.0, y_min=8.0, y_max=8.0))

    adjusted_start = find_nearest_free_cell(
        costmap=costmap,
        target_cell=original_start,
        max_search_radius=2,
    )
    assert adjusted_start is not None
    result = run_planning.plan_with_optional_goal_adjustment(
        costmap=costmap,
        start=adjusted_start,
        goal=original_goal,
        goal_in_obstacle=True,
        auto_adjust_goal=True,
        max_goal_search_radius=2,
        allow_diagonal=True,
    )

    assert result["plan"].success
    assert result["goal_adjusted"] is True
    assert result["adjusted_goal_grid"] is not None
    assert result["plan"].path[0] == adjusted_start
    assert result["plan"].path[-1] == result["adjusted_goal_grid"]


def test_components_detect_disconnected_start_goal() -> None:
    """Separated free-space regions should produce distinct component ids."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=4.0, x_max=4.0, y_min=0.0, y_max=9.0))
    components = label_free_space_components(costmap, allow_diagonal=False)
    start = GridPoint(0, 0)
    goal = GridPoint(8, 8)
    run_planning = load_run_planning_module()

    start_component = components.component_id_at(start)
    goal_component = components.component_id_at(goal)
    planner_message = run_planning.resolve_planner_message(
        plan_message="start_goal_disconnected",
        path_found=False,
        collision_flag=False,
        start_in_obstacle=False,
        goal_in_obstacle=False,
    )

    assert start_component is not None
    assert goal_component is not None
    assert start_component != goal_component
    assert planner_message == "start_goal_disconnected"


def test_auto_adjust_goal_prefers_start_component() -> None:
    """Goal search should choose a free goal connected to the adjusted start."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=5.0, x_max=5.0, y_min=0.0, y_max=9.0))
    components = label_free_space_components(costmap, allow_diagonal=False)
    start = GridPoint(0, 0)
    original_goal = GridPoint(8, 8)
    start_component = components.component_id_at(start)

    adjusted_goal = find_nearest_free_goal(
        costmap=costmap,
        original_goal=original_goal,
        max_search_radius=10,
        components=components,
        required_component_id=start_component,
    )

    assert adjusted_goal is not None
    assert components.component_id_at(adjusted_goal) == start_component


def test_connected_goal_search_returns_none_when_radius_too_small() -> None:
    """Connected goal search should fail clearly when no same-component cell is nearby."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=5.0, x_max=5.0, y_min=0.0, y_max=9.0))
    components = label_free_space_components(costmap, allow_diagonal=False)
    start_component = components.component_id_at(GridPoint(0, 0))
    original_goal = GridPoint(8, 8)
    run_planning = load_run_planning_module()

    adjusted_goal = find_nearest_free_goal(
        costmap=costmap,
        original_goal=original_goal,
        max_search_radius=1,
        components=components,
        required_component_id=start_component,
    )
    planner_message = run_planning.resolve_planner_message(
        plan_message="no_connected_goal_nearby",
        path_found=False,
        collision_flag=False,
        start_in_obstacle=False,
        goal_in_obstacle=False,
    )

    assert adjusted_goal is None
    assert planner_message == "no_connected_goal_nearby"


def test_component_metrics_are_complete() -> None:
    """Free-space component analysis should expose complete map diagnostics."""
    costmap = make_costmap()
    costmap.add_static_obstacle(StaticObstacle(x_min=4.0, x_max=4.0, y_min=0.0, y_max=9.0))

    components = label_free_space_components(costmap, allow_diagonal=False)

    assert components.num_components == 2
    assert components.largest_component_size > 0
    assert components.num_free_cells == 90
    assert components.num_obstacle_cells == 10
    assert components.free_cell_ratio == 0.9
    assert components.obstacle_cell_ratio == 0.1


def test_no_free_goal_nearby_message_is_preserved() -> None:
    """Planning script should expose no_free_goal_nearby as a distinct safe failure."""
    run_planning = load_run_planning_module()

    planner_message = run_planning.resolve_planner_message(
        plan_message="no_free_goal_nearby",
        path_found=False,
        collision_flag=False,
        start_in_obstacle=False,
        goal_in_obstacle=True,
    )
    final_action = run_planning.resolve_final_action(
        risk_level="high",
        safe_path_flag=False,
        planner_message=planner_message,
    )

    assert planner_message == "no_free_goal_nearby"
    assert final_action == "stop_or_wait"


def test_goal_adjustment_distance_reports_grid_and_world_units() -> None:
    """Goal adjustment metrics should distinguish grid-cell and world distances."""
    costmap = make_costmap()
    run_planning = load_run_planning_module()

    distances = run_planning.compute_goal_adjustment_distances(
        costmap=costmap,
        original_goal=GridPoint(55, 60),
        adjusted_goal=GridPoint(66, 58),
    )

    assert distances["grid"] == math.hypot(11, -2)
    assert distances["world"] == math.hypot(11, -2) * costmap.resolution_meters


def test_path_found_with_collision_is_not_successful() -> None:
    """Planner metrics should mark colliding paths as unsafe even when A* found a path."""
    costmap = make_costmap()
    costmap.add_pedestrian_risk(WorldPoint(1.0, 0.0), radius_meters=0.6, hard_obstacle=False)
    grid_path = [GridPoint(0, 0), GridPoint(0, 1), GridPoint(0, 2)]
    world_path = [costmap.grid_to_world(point) for point in grid_path]
    run_planning = load_run_planning_module()

    metrics = run_planning.compute_planning_metrics(
        costmap=costmap,
        grid_path=grid_path,
        world_path=world_path,
        pedestrian_points=costmap.pedestrian_points,
        collision_distance=1.0,
        obstacle_threshold=costmap.pedestrian_risk_cost,
        path_found=True,
    )

    assert metrics["path_found"] is True
    assert metrics["collision_flag"] is True
    assert metrics["safe_path_flag"] is False
    assert metrics["success_flag"] is False


def load_run_planning_module():
    """Load the planning script as a module for metrics tests."""
    script_path = Path("scripts/run_planning.py").resolve()
    spec = importlib.util.spec_from_file_location("run_planning_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
