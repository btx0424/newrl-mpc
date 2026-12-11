"""Sampling-based MPC on NewRL."""


def register(store, project):
    from .scenarios import register as register_scenarios
    from .tasks import G1Carry, G1Climb, g1_robokit_gains

    store.store(f"{project}:G1RobokitGains", g1_robokit_gains, group="robot")
    store.store(f"{project}:G1Carry", G1Carry, group="task", factory=True)
    store.store(f"{project}:G1Climb", G1Climb, group="task", factory=True)
    register_scenarios(store, project)
