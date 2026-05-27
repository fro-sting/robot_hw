import math


def flat_ground(x: float) -> float:
    return 0.0


def sine_ground(x: float) -> float:
    return 0.03 * math.sin(2.0 * math.pi * x / 1.5) + 0.015 * math.sin(
        2.0 * math.pi * x / 0.5
    )


def step_ground(x: float) -> float:
    if x < 1.5:
        return 0.0
    if x < 3.0:
        return 0.03
    if x < 4.5:
        return -0.02
    if x < 6.0:
        return 0.05
    return 0.0


def get_ground_height(x: float, scenario: str) -> float:
    if scenario in ["flat", "push"]:
        return flat_ground(x)
    if scenario in ["terrain", "combined"]:
        return sine_ground(x)
    if scenario == "step":
        return step_ground(x)
    return flat_ground(x)


def get_ground_slope(x: float, scenario: str) -> float:
    eps = 1e-3
    return (get_ground_height(x + eps, scenario) - get_ground_height(x - eps, scenario)) / (
        2.0 * eps
    )
