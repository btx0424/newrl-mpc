"""Command-line solver settings for the executed system and the planner model."""

import argparse
from dataclasses import replace

from newrl.core.configs import EnvironmentConfig
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig

CONTROL_DT = 0.02


def add_solver_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("solver")
    group.add_argument("--solver", choices=("mujoco", "steel"), default="mujoco")
    group.add_argument("--substeps", type=int, default=2)
    group.add_argument("--solver-iterations", type=int, nargs=2, default=(30, 40), metavar=("ITERS", "LS"),
                       help="MuJoCo solver and linesearch iteration caps")
    group.add_argument("--steel-iterations", type=int, default=12)
    group.add_argument("--steel-friction", choices=("point", "patches"), default="patches")
    group = parser.add_argument_group("planner model (defaults: the executor's settings)")
    group.add_argument("--planner-substeps", type=int, default=None)
    group.add_argument("--planner-solver-iterations", type=int, nargs=2, default=None, metavar=("ITERS", "LS"))
    group.add_argument("--planner-steel-iterations", type=int, default=None)


def _solver(args: argparse.Namespace, iterations: tuple[int, int], steel_iterations: int):
    if args.solver == "steel":
        # The default capacity (128) overflows with the G1's contacts and joint limits.
        return SteelSimConfig(
            iterations=steel_iterations, articulation_constraint_max=512, friction=args.steel_friction
        )
    return MujocoSimConfig(nconmax=120, njmax=500, iterations=iterations[0], ls_iterations=iterations[1])


def environment_configs(
    args: argparse.Namespace, config: EnvironmentConfig
) -> tuple[EnvironmentConfig, EnvironmentConfig]:
    """The executed system and the planner model built from `config` and the solver arguments."""

    def settings(substeps: int, iterations: tuple[int, int], steel_iterations: int) -> EnvironmentConfig:
        solver = _solver(args, iterations, steel_iterations)
        return replace(config, sim_dt=CONTROL_DT / substeps, substeps=substeps, solver=solver)

    executor = settings(args.substeps, tuple(args.solver_iterations), args.steel_iterations)
    planner = settings(
        args.planner_substeps or args.substeps,
        tuple(args.planner_solver_iterations or args.solver_iterations),
        args.planner_steel_iterations or args.steel_iterations,
    )
    return executor, planner


def describe(config: EnvironmentConfig) -> str:
    solver = config.solver
    if isinstance(solver, SteelSimConfig):
        detail = f"steel {solver.iterations} iterations, {solver.friction} friction"
    else:
        detail = f"mujoco {solver.iterations}/{solver.ls_iterations} iterations"
    return f"{config.substeps} substeps, {detail}"
