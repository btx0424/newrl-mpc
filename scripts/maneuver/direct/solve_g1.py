"""Jointly solve G1 maneuver, contact forces and held NewRL position commands."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import casadi as ca
import numpy as np
from anyflip.to import tasks
from anyflip.to.solve import initial_guess
from anyflip.to.unified import convert_initial_guess, problem_to_motion_spec
from anyto import Robot
from anyto.collocation import run_ipopt_nlp
from anyto.unified.compiler import compile_motion, pack_initial_guess, unpack_motion


def solve(model, angle, out, forward=0.):
    r = Robot(model, symmetrize=False)
    c = r.spec["control"]
    np.testing.assert_allclose(r.mass, c["mass"])
    if isinstance(angle, str):
        from anyflip import CONFIG_DIR

        targets = json.loads((CONFIG_DIR / "g1.json").read_text())["targets"]
        row = next(t for t in targets if t["id"] == angle)
    else:
        row = {
            "id": f"turn{angle}",
            "start": "stand",
            "end": "stand",
            "middle": {"action": "jump", "yaw": angle},
        }
    pb = tasks.make_problem(tasks.parse(row, r), r)
    pb.mirror = None  # Full joint coordinates for the independent drives.
    pb.q_end[0] += forward  # A stand-to-stand jump that lands this far ahead.
    for i, name in enumerate(r.names):
        bounds = r.spec["limit_overrides"][name]
        np.testing.assert_allclose(
            [r.tau_max[i], r.w_max[i], r.tree.armature[r.iv[i]]],
            [bounds["effort"], bounds["velocity"], r.spec["armature"][name]],
        )
    # AnyFlip puts the sole sites at ground level. Align their effective contact
    # plane with the installed reset (5 mm compression in the cached model).
    np.testing.assert_allclose(pb.q_start[2], c["height"], atol=1e-6)
    dt = c["dt"] * c["substeps"]
    # Two 20 ms position commands per 40 ms interval, then one final hold.
    counts = (14, 13, 19) if isinstance(angle, str) and not forward else (13, 11, 22)
    for phase, n in zip(pb.phases, counts, strict=True):
        if not phase.T[0] <= 2 * n * dt <= phase.T[1]:
            raise ValueError(f"Invalid {phase.name} duration")
        phase.n = n
        phase.T = (2 * n * dt, 2 * n * dt)
    spec = problem_to_motion_spec(pb, task_id=row["id"])
    spec = replace(spec, phases=tuple(replace(p, grid_weights=np.ones(p.n) / p.n) for p in spec.phases))
    compiled = compile_motion(spec)
    nlp = compiled.nlp
    kp, kd = r.pd
    sv = spec.bodies[0].sv
    defaults, scales = np.array(c["defaults"]), np.array(c["scales"])
    if compiled.body_syms["robot"]["sub"]["is_mir"]:
        raise ValueError("G1 jump turns require independent left/right actions")
    ids = []
    for phase in compiled.phases:
        b = phase["bodies"]["robot"]
        q, v, u = b["Q"][r.iq], b["Vs"][r.iv], b["Un"]
        for half in range(2):
            a = nlp.var(r.nj, phase["p"].n, lb=-5, ub=5)
            ids.append(a)
            args = [
                a,
                q[:, :-1],
                b["Qm"][r.iq],
                q[:, 1:],
                v[:, :-1],
                b["Vms"][r.iv],
                v[:, 1:],
                u[:, :-1],
                b["Um"],
                u[:, 1:],
            ]

            def drive(action, q0, qm, q1, v0, vm, v1, u0, um, u1, half=half):
                target = defaults + scales * action
                # Quadratic interpolants through endpoints and midpoint.
                # Match torque impulse over one hold and bound each PD sample.
                residual = 0
                for i in range(c["substeps"]):
                    t = (half + i / c["substeps"]) / 2

                    def interp(x, y, z, t=t):
                        return (1 - t) * (1 - 2 * t) * x + 4 * t * (1 - t) * y + t * (2 * t - 1) * z

                    torque = (kp * (target - interp(q0, qm, q1)) - kd * sv * interp(v0, vm, v1)) / r.tau_max
                    yield torque, -1, 1
                    residual += torque - interp(u0, um, u1)
                yield residual / c["substeps"], 0, 0

            nlp.subject_to(drive, args)
    actions = np.hstack([np.stack(ids[i : i + 2], axis=-1).reshape(r.nj, -1) for i in range(0, len(ids), 2)])
    nlp.minimize(lambda a, b: 0.0001 * ca.sumsqr(a - b), [actions[:, 1:], actions[:, :-1]])
    x0 = pack_initial_guess(compiled, convert_initial_guess(pb, initial_guess(pb)))
    out.mkdir(parents=True, exist_ok=False)
    x, info = run_ipopt_nlp(
        nlp,
        x0,
        max_iter=350,
        verbose=True,
        ipopt={
            "ipopt.acceptable_tol": 0.01,
            "ipopt.acceptable_constr_viol_tol": 1e-6,
            "ipopt.acceptable_iter": 8,
            "ipopt.acceptable_obj_change_tol": 0.005,
        },
    )
    receipt = {
        key: info[key] for key in ("ok", "status", "iters", "wall_s", "setup_s", "objective", "inf_pr_last")
    }
    receipt.update(angle=angle, forward=forward, phase_steps=[2 * n for n in counts])
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    if not info["ok"] or not np.isfinite(x).all():
        raise RuntimeError(receipt)
    sol = unpack_motion(compiled, x)
    ref = np.hstack([p["bodies"]["robot"]["Q"][:, :-1] for p in sol])
    commands = x[actions].T
    commands = np.vstack([commands, commands[-1]])
    # The commands cover the jump; the collector holds the last one through recovery.
    if commands.shape[1] != r.nj or len(commands) > c["horizon"] or np.abs(commands).max() > 5.000001:
        raise ValueError("Invalid solution shape or bounds")
    np.savez(out / "actions.npz", actions=commands.astype(np.float32), names=r.names, reference=ref.T)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("angle", choices=("90", "270", "stand_front360", "stand_right360", "stand_jump"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--forward", type=float, default=0., help="landing distance ahead in metres")
    args = parser.parse_args()
    solve(args.model, int(args.angle) if args.angle.isdigit() else args.angle, args.out, args.forward)
