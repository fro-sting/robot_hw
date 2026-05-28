def get_disturbance_force(t: float, scenario: str) -> float:
    if scenario == "push":
        push_events = [
            (4.5, 0.35, 100.0),
            (5.8, 0.35, -100.0),
            (7.1, 0.35, 90.0),
            (8.4, 0.35, -90.0),
            (9.7, 0.35, 80.0),
        ]
        for start, duration, force in push_events:
            if start <= t <= start + duration:
                return force
        return 0.0

    if scenario == "combined":
        push_events = [
            (4.5, 0.35, 100.0),
            (5.8, 0.35, -100.0),
            (7.1, 0.35, 90.0),
            (8.4, 0.35, -90.0),
            (9.7, 0.35, 80.0),
        ]
        for start, duration, force in push_events:
            if start <= t <= start + duration:
                return force
        return 0.0

    return 0.0
