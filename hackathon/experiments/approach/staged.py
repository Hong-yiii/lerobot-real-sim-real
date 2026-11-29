type Goals = dict[str, list[float]]

RAISED_WRIST_FLEX_RAD = 0.50


def plan(starts: Goals, goals: Goals) -> list[Goals]:
    lifted_starts = {
        arm: [pan, shoulder, elbow, RAISED_WRIST_FLEX_RAD, wrist_roll]
        for arm, (pan, shoulder, elbow, _, wrist_roll) in starts.items()
    }
    lifted_goals = {
        arm: [pan, shoulder, elbow, RAISED_WRIST_FLEX_RAD, wrist_roll]
        for arm, (pan, shoulder, elbow, _, wrist_roll) in goals.items()
    }
    return [lifted_starts, lifted_goals, goals]
