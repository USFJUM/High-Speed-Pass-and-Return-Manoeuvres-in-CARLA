"""Scenario completion checks independent of CARLA runtime imports."""


def scenario_goal_met(scenario, npcs, expected_npcs):
    """True only when the danger really happened / was passed. npcs: all cars; only
    hazard cars count. A missing hazard spawn invalidates the episode."""
    hazards = [n for n in npcs if n.hazard]
    if expected_npcs <= 0 or len(hazards) != expected_npcs:
        return False
    if scenario == "pass_return":
        return all(n.passed for n in hazards)
    return False
