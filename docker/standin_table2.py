"""STAND-IN for Table II of the RigPI paper, on trajectories simulated by us.

The robot measurements of the paper are not released. This script keeps the
paper's ground-truth mass and principal inertia and its two printed VLM initial
guesses, and simulates the interaction. Everything else is an ASSUMPTION of this
script: centre of mass, geometry, motion, bounds, contact load, prior for the
centre of mass and friction, and noise model (built from the sensor resolution
printed in the paper). The numbers cannot confirm or refute the paper's table.
"""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rigpi.backends import (
    NewtonFeatherstoneBackend,
    NewtonSemiImplicitBackend,
    RigidBodyInitialState,
)
from rigpi.bounds import ParameterBounds
from rigpi.data import InteractionTrajectory
from rigpi.losses import pose_loss
from rigpi.optimizer import RigPIOptimizer
from rigpi.parameters import PhysicalParameters, RawPhysicalParameters

G = 9.81
STEPS = 100
FREE_DT, JOINT_DT = 0.005, 0.006
# The backends default to 1e-3; with bodies of 20 g the explicit friction then chatters.
FREE_FRICTION_SCALE = 0.05
FORCE_RES, TORQUE_RES = 1 / 80, 1 / 2000  # paper, Sec. V-B
POSITION_NOISE, ANGLE_NOISE = 1e-4, np.deg2rad(0.05)
PAYLOAD = 5.0  # xArm6, for the random initialisation

# kind, mass, principal inertia (paper, Table II), com and friction (assumed),
# then the paper's Init(Intern-S1) and Init(Gemini-3 Pro) as (mass, inertia).
OBJECTS = {
    "cube": ("free", 2.00e-2, (5.33e-6,) * 3, (0.02, 0.02, 0.02), 0.386,
             (8.00e-2, (2.13e-5,) * 3), (5.40e-2, (1.10e-5,) * 3)),
    "sphere": ("free", 2.00e-2, (5.00e-6,) * 3, (0.025, 0.025, 0.025), 0.356,
               (7.85e-2, (1.96e-5,) * 3), (6.87e-2, (1.73e-5,) * 3)),
    "apple": ("free", 4.16e-2, (1.22e-5, 1.22e-5, 1.12e-5), (0.027, 0.027, 0.027), 0.377,
              (1.30e-1, (6.50e-5,) * 3), (7.00e-2, (4.33e-5, 4.33e-5, 3.66e-5))),
    "drawer": ("prismatic", 1.11, (1.25e-3, 1.14e-2, 1.02e-2), (0.17, 0.02, 0.04), 0.287,
               (2.95, (3.56e-2, 3.56e-2, 6.02e-2)), (1.60, (1.20e-2, 1.80e-2, 2.00e-2))),
    "cabinet_door": ("revolute", 8.72e-1, (8.00e-3, 8.00e-3, 1.60e-2), (0.166, 0.0, 0.0), 0.429,
                     (9.80e-1, (1.00e-2, 1.31e-2, 2.30e-2)), (7.70e-1, (7.00e-3, 7.00e-3, 1.40e-2))),
    "oven_door": ("revolute", 6.42e-2, (1.12e-4, 3.62e-4, 4.74e-4), (0.0, 0.0725, 0.0), 0.4,
                  (1.25e-1, (3.50e-4, 4.50e-4, 1.03e-3)), (8.00e-2, (1.40e-4, 5.00e-4, 5.20e-4))),
}  # fmt: skip
# joint axis in the body frame, and rpy of the joint frame in the world
JOINTS = {
    "drawer": ("1 0 0", (0.0, 0.0, 0.0)),
    "cabinet_door": ("0 1 0", (np.pi / 2, 0.0, 0.0)),  # vertical hinge
    "oven_door": ("1 0 0", (0.0, 0.0, 0.0)),  # horizontal hinge
}
JOINT_RADIUS = 0.01


def t32(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def rotation(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def vee(matrix):
    skew = 0.5 * (matrix - matrix.T)
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


def physical(mass, com, inertia, friction):
    return PhysicalParameters(
        mass=t32([mass]), com=t32(com), inertia=t32(np.diag(inertia)), friction=t32([friction])
    )


def trajectory_from(time, force, torque, point):
    steps = len(time)
    return InteractionTrajectory(
        time=t32(time),
        position=torch.zeros((steps, 3)),
        quaternion_xyzw=t32([[0, 0, 0, 1]] * steps),
        force=t32(force),
        torque=t32(torque),
        application_point=t32(point),
    )


def free_motion(time, variant):
    """Reference pose of the body origin; variant 1 is the held-out motion."""
    ramp = 1 - np.cos(np.pi * np.minimum(time / 0.15, 1.0))
    ramp *= 0.5
    if variant == 0:
        position = ramp * np.array(
            [0.05 * np.sin(9 * time), 0.04 * np.sin(7 * time + 0.5), 0.01 * np.sin(11 * time)]
        )
        angles = ramp * np.array(
            [0.5 * np.sin(12 * time), 0.5 * np.sin(10 * time + 1.0), 0.5 * np.sin(14 * time + 2.0)]
        )
    else:
        position = ramp * np.array(
            [0.04 * np.sin(6 * time + 1.0), 0.05 * np.sin(10 * time), 0.01 * np.sin(8 * time)]
        )
        angles = ramp * np.array(
            [0.4 * np.sin(9 * time + 1.5), 0.6 * np.sin(11 * time), 0.4 * np.sin(8 * time + 0.7)]
        )
    return position, rotation(angles)


def free_kinematics(time, variant, h=1e-4):
    p0, r0 = free_motion(time, variant)
    pp, rp = free_motion(time + h, variant)
    pm, rm = free_motion(time - h, variant)
    velocity, acceleration = (pp - pm) / (2 * h), (pp - 2 * p0 + pm) / h**2
    omega_p, omega_m = vee(rp @ r0.T) / h, vee(r0 @ rm.T) / h
    return p0, r0, velocity, acceleration, 0.5 * (omega_p + omega_m), (omega_p - omega_m) / h


def contact_terms(r, v, w, contact_body):  # same smoothing as the backend
    lever = r @ contact_body
    tangent = v + np.cross(w, lever)
    tangent[2] = 0.0
    speed = np.linalg.norm(tangent)
    return lever, -np.tanh(speed / FREE_FRICTION_SCALE) * tangent / max(speed, 1e-12)


def free_wrench(name, variant, dt=FREE_DT):
    _, mass, inertia, com, friction = OBJECTS[name][:5]
    com = np.array(com)
    # Wrench and contact force act at the true COM (paper, Sec. IV-A: the wrench "is
    # applied to the center of mass"). A constant load below the COM would be an
    # inverted pendulum with a growth rate of about 27 1/s for the 20 g cube.
    contact = com
    time = np.arange(STEPS) * dt
    normal = np.array([0, 0, mass * G])
    force, torque, point = [], [], []
    for t in time[:-1]:
        p, r, v, a, w, alpha = free_kinematics(t + 0.5 * dt, variant)
        rc = r @ com
        acceleration = a + np.cross(alpha, rc) + np.cross(w, np.cross(w, rc))
        lever, direction = contact_terms(r, v, w, contact)
        support = normal + friction * mass * G * direction
        applied = mass * acceleration + np.array([0, 0, mass * G]) - support
        inertia_world = r @ np.diag(inertia) @ r.T
        moment = inertia_world @ alpha + np.cross(w, inertia_world @ w)
        grip = p + rc
        moment -= np.cross(lever - rc, support) + np.cross(grip - p - rc, applied)
        force.append(applied)
        torque.append(moment)
        point.append(grip)
    p0, r0 = free_motion(0.0, variant)
    if not (np.allclose(p0, 0) and np.allclose(r0, np.eye(3))):
        raise ValueError("reference must start at the identity pose")
    return trajectory_from(time, force, torque, point), contact


def free_backend(name, trajectory, contact):
    state = RigidBodyInitialState(torch.zeros(3), t32([0, 0, 0, 1]), torch.zeros(3), torch.zeros(3))
    return NewtonSemiImplicitBackend.from_trajectory(
        trajectory,
        state,
        gravity=-G,
        normal_force=OBJECTS[name][1] * G,
        contact_point_body=tuple(contact.tolist()),
        friction_velocity_scale=FREE_FRICTION_SCALE,
        device="cpu",
    )


URDF = """<?xml version="1.0"?>
<robot name="standin"><link name="base"><inertial><mass value="0.001"/><origin xyz="0 0 0"/>
<inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial></link>
<link name="moving_link"><inertial><mass value="1"/><origin xyz="0 0 0"/>
<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link>
<joint name="joint" type="{kind}"><parent link="base"/><child link="moving_link"/>
<origin xyz="0 0 0" rpy="{rpy}"/><axis xyz="{axis}"/>
<limit lower="-3" upper="3" effort="1000" velocity="100"/>
<dynamics damping="0" friction="0"/></joint></robot>
"""


def joint_wrench(name, variant, dt=JOINT_DT):
    kind, mass, inertia, com, friction = OBJECTS[name][:5]
    com = np.array(com)
    axis_body = np.array([float(v) for v in JOINTS[name][0].split()])
    base = rotation(np.array(JOINTS[name][1]))
    amplitude = {"drawer": 0.1, "cabinet_door": 0.4, "oven_door": -0.4}[name]
    speeds = (10.0, 16.0) if variant == 0 else (8.0, 18.0)

    def reference(t):
        return amplitude * ((1 - np.cos(speeds[0] * t)) / 2 + 0.3 * (1 - np.cos(speeds[1] * t)) / 2)

    axis = base @ axis_body
    arm_body = 2 * com
    if kind == "revolute":
        arm_body = arm_body - axis_body * (arm_body @ axis_body)
    time = np.arange(STEPS) * dt
    h = 1e-4
    force, point = [], []
    for t in time[:-1] + 0.5 * dt:
        q = reference(t)
        qd = (reference(t + h) - reference(t - h)) / (2 * h)
        qdd = (reference(t + h) - 2 * q + reference(t - h)) / h**2
        load = friction * mass * G * np.tanh(qd / 1e-3)
        if kind == "prismatic":
            force.append(axis * (mass * qdd + load))
            point.append(base @ arm_body + axis * q)
        else:
            r = base @ rotation(axis_body * q)
            rc, arm = r @ com, r @ arm_body
            spin = axis_body @ np.diag(inertia) @ axis_body
            spin += mass * np.sum(np.cross(axis_body, com) ** 2)
            gravity = axis @ np.cross(rc, [0, 0, -mass * G])
            moment = spin * qdd + load * JOINT_RADIUS - gravity
            direction = np.cross(axis, arm)
            force.append(direction * moment / (direction @ direction))
            point.append(arm)
    return trajectory_from(time, force, np.zeros((STEPS - 1, 3)), point)


def joint_backend(name, trajectory):
    kind = OBJECTS[name][0]
    axis, rpy = JOINTS[name]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "standin.urdf"
        text = URDF.format(kind=kind, axis=axis, rpy=" ".join(str(v) for v in rpy))
        path.write_text(text, encoding="utf-8")
        return NewtonFeatherstoneBackend.from_urdf(
            path,
            trajectory,
            body_index=1,
            joint_dof_index=0,
            initial_joint_q=torch.zeros(1),
            initial_joint_qd=torch.zeros(1),
            joint_type=kind,
            friction_normal_force=OBJECTS[name][1] * G,
            friction_effective_radius=JOINT_RADIUS if kind == "revolute" else None,
            device="cpu",
        )


def make_backend(name, variant, noise=0.0, seed=0, quantise=False):
    if OBJECTS[name][0] == "free":
        trajectory, contact = free_wrench(name, variant)
    else:
        trajectory, contact = joint_wrench(name, variant), None
    if quantise:
        rng = np.random.default_rng(1000 + seed)
        for field, step in ((trajectory.force, FORCE_RES), (trajectory.torque, TORQUE_RES)):
            value = field.numpy() + noise * step * rng.standard_normal(field.shape)
            field.copy_(t32(np.round(value / step) * step))
    if contact is None:
        return joint_backend(name, trajectory)
    return free_backend(name, trajectory, contact)


def truth(name):
    _, mass, inertia, com, friction = OBJECTS[name][:5]
    return physical(mass, com, inertia, friction)


def noisy_pose(position, quaternion, seed):
    rng = np.random.default_rng(2000 + seed)
    position = position + t32(POSITION_NOISE * rng.standard_normal(position.shape))
    small = t32(0.5 * ANGLE_NOISE * rng.standard_normal((len(quaternion), 3)))
    x, y, z, w = quaternion.unbind(-1)
    a, b, c = small.unbind(-1)
    turned = torch.stack(
        (x + a * w + b * z - c * y, y + b * w + c * x - a * z, z + c * w + a * y - b * x,
         w - a * x - b * y - c * z), dim=-1
    )  # fmt: skip
    return position, turned / turned.norm(dim=-1, keepdim=True)


def initial_guess(name, init, seed):
    com = np.array(OBJECTS[name][3])
    if init == "random":
        rng = np.random.default_rng(3000 + seed)
        mass = rng.uniform(0.01, PAYLOAD)
        side = rng.uniform(0.02, 0.4, 3)
        inertia = mass / 12 * (np.sum(side**2) - side**2)
        return mass, inertia, rng.uniform(-0.3, 0.3, 3), rng.uniform(0.05, 0.8), False
    mass, inertia = OBJECTS[name][5 if init == "intern" else 6]
    inertia = np.array(inertia)
    largest = int(np.argmax(inertia))
    limit = 0.999 * (inertia.sum() - inertia[largest])
    projected = bool(inertia[largest] > limit)
    inertia[largest] = min(inertia[largest], limit)
    return mass, inertia, 1.25 * com, 0.25, projected


def bounds_for(mass, inertia, com, random):
    spread = np.maximum(np.abs(com), 0.02) if not random else np.full(3, 0.3)
    centre = com if not random else np.zeros(3)
    off = 0.25 * inertia.max() * (1 - np.eye(3))
    return ParameterBounds(
        mass_lower=t32([0.02 * mass if not random else 1e-3]),
        mass_upper=t32([2 * mass if not random else PAYLOAD]),
        com_lower=t32(centre - spread),
        com_upper=t32(centre + spread),
        inertia_lower=t32(np.diag(0.02 * inertia) - off),
        inertia_upper=t32(np.diag(2 * inertia) + off),
        friction_lower=t32([0.05]),
        friction_upper=t32([0.8]),
    )


def error_report(name, fitted):
    _, mass, inertia, com, friction = OBJECTS[name][:5]
    diagonal = np.diag(fitted["inertia"])
    return {
        "mass": abs(fitted["mass"] / mass - 1),
        "inertia": (np.abs(diagonal / np.array(inertia) - 1)).tolist(),
        "com_m": float(np.linalg.norm(np.array(fitted["com"]) - np.array(com))),
        "friction": abs(fitted["friction"] / friction - 1),
    }


def fit(job):
    name, init, level, seed = job
    torch.set_num_threads(1)
    target = [v.detach() for v in make_backend(name, 0)(truth(name))]
    noise = {"clean": 0.0, "rounded": 0.0, "noisy": 1.0}[level]
    if level == "noisy":
        target = noisy_pose(*target, seed)
    backend = make_backend(name, 0, noise, seed, quantise=level != "clean")
    mass, inertia, com, friction, projected = initial_guess(name, init, seed)
    raw = RawPhysicalParameters.from_physical(t32([mass]), t32(com), t32(inertia), t32([friction]))
    optimizer = RigPIOptimizer(
        bounds=bounds_for(mass, inertia, com, init == "random"), penalty_weight=0.1, iterations=200
    )
    record = {"object": name, "init": init, "level": level, "seed": seed, "projected": projected}
    try:
        result = optimizer.identify(raw, lambda p: pose_loss(*backend(p), *target))
    except ValueError as error:
        return {**record, "failed": str(error)}
    final = result.parameters
    fitted = {
        "mass": float(final.mass),
        "com": final.com.tolist(),
        "inertia": final.inertia.tolist(),
        "friction": float(final.friction),
    }
    heldout = make_backend(name, 1)
    with torch.no_grad():
        heldout_loss = float(pose_loss(*heldout(final), *heldout(truth(name))))
        truth_loss = float(pose_loss(*backend(truth(name)), *target))
    return {
        **record,
        "fitted": fitted,
        "errors": error_report(name, fitted),
        "loss_initial": result.history[0].pose_loss,
        "loss_final": result.history[-1].pose_loss,
        "loss_of_true_parameters": truth_loss,
        "iterations": result.history[-1].iteration,
        "heldout_loss": heldout_loss,
    }


def least_squares(name, level, seed):
    """Atkeson-style linear estimate (free bodies only) from polynomial-smoothed poses."""
    trajectory, contact = free_wrench(name, 0)
    position, quaternion = (v.detach() for v in make_backend(name, 0)(truth(name)))
    force, torque = trajectory.force.numpy().copy(), trajectory.torque.numpy().copy()
    if level == "noisy":
        position, quaternion = noisy_pose(position, quaternion, seed)
        rng = np.random.default_rng(1000 + seed)
        force += FORCE_RES * rng.standard_normal(force.shape)
        torque += TORQUE_RES * rng.standard_normal(torque.shape)
        force = np.round(force / FORCE_RES) * FORCE_RES
        torque = np.round(torque / TORQUE_RES) * TORQUE_RES
    time = trajectory.time.numpy().astype(float)
    quaternion = quaternion.numpy().astype(float)
    quaternion *= np.sign(np.sum(quaternion * quaternion[:1], axis=1, keepdims=True))
    angle = 2 * np.arccos(np.clip(quaternion[:, 3:], -1, 1))
    vector = quaternion[:, :3] * angle / np.maximum(np.sin(angle / 2), 1e-9)
    fits = [np.polynomial.Polynomial.fit(time, column, 11)
            for column in np.hstack((position.numpy(), vector)).T]  # fmt: skip

    def pose(t):
        value = np.array([f(t) for f in fits])
        return value[:3], rotation(value[3:])

    rows, right = [], []
    load, h = OBJECTS[name][1] * G, 1e-4
    for k in range(3, STEPS - 4):
        t = time[k] + 0.5 * (time[1] - time[0])
        (p, r), (pp, rp), (pm, rm) = pose(t), pose(t + h), pose(t - h)
        v, a = (pp - pm) / (2 * h), (pp - 2 * p + pm) / h**2
        w1, w0 = vee(rp @ r.T) / h, vee(r @ rm.T) / h
        w, alpha = 0.5 * (w0 + w1), (w1 - w0) / h
        lever, direction = contact_terms(r, v, w, contact)
        lift = a + np.array([0, 0, G])
        known = np.array([0, 0, load])
        columns = [np.concatenate((lift, np.zeros(3)))]
        for axis in np.eye(3):
            e = r @ axis
            linear = np.cross(alpha, e) + np.cross(w, np.cross(w, e))
            columns.append(np.concatenate((linear, np.cross(e, lift))))
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            unit = np.zeros((3, 3))
            unit[i, j] = unit[j, i] = 1
            world = r @ unit @ r.T
            columns.append(np.concatenate((np.zeros(3), world @ alpha + np.cross(w, world @ w))))
        drag = load * direction
        columns.append(-np.concatenate((drag, np.cross(lever, drag))))
        arm = trajectory.application_point[k].numpy() - p
        total = np.concatenate((force[k] + known, torque[k] + np.cross(arm, force[k])
                                + np.cross(lever, known)))  # fmt: skip
        weight = np.repeat([1 / FORCE_RES, 1 / TORQUE_RES], 3)
        rows.append(np.array(columns).T * weight[:, None])
        right.append(total * weight)
    solution = np.linalg.lstsq(np.vstack(rows), np.concatenate(right), rcond=None)[0]
    mass, com = solution[0], solution[1:4] / solution[0]
    i = solution[4:10]
    inertia = np.array([[i[0], i[3], i[4]], [i[3], i[1], i[5]], [i[4], i[5], i[2]]])
    inertia -= mass * (com @ com * np.eye(3) - np.outer(com, com))
    fitted = {"mass": float(mass), "com": com, "inertia": inertia, "friction": float(solution[10])}
    return error_report(name, fitted)


def sensitivity(name):
    """Pose loss caused by +10 % in one parameter at the true values (0 = not observable)."""
    _, mass, inertia, com, friction = OBJECTS[name][:5]
    backend = make_backend(name, 0)
    with torch.no_grad():
        target = [v.clone() for v in backend(truth(name))]
        cosine = (target[1] @ target[1][0]).abs().clamp(max=1)
        result = {
            "rotation_deg": float(torch.rad2deg(2 * torch.arccos(cosine)).max()),
            "travel_m": float((target[0] - target[0][0]).norm(dim=-1).max()),
        }
        if OBJECTS[name][0] == "free":
            reference = [free_motion(k * FREE_DT, 0)[0] for k in range(STEPS)]
            result["off_reference_m"] = float((target[0] - t32(reference)).norm(dim=-1).max())
        for index, label in enumerate(("mass", "Ixx", "Iyy", "Izz", "com", "friction")):
            values = [mass, np.array(inertia), np.array(com), friction]
            if index == 0:
                values[0] = 1.1 * mass
            elif index < 4:
                values[1][index - 1] *= 1.1
            elif index == 4:
                values[2] = 1.1 * values[2]
            else:
                values[3] = 1.1 * friction
            changed = physical(values[0], values[2], values[1], values[3])
            result[label] = float(pose_loss(*backend(changed), *target))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON-lines file; existing jobs are kept")
    parser.add_argument("--objects", nargs="+", default=list(OBJECTS))
    parser.add_argument("--levels", nargs="*", default=["clean", "rounded", "noisy"])
    parser.add_argument("--inits", nargs="+", default=["intern", "gemini", "random"])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="rigpi_")) / "standin.jsonl"
    print("[standin] SIMULATED BY US; not the data of the paper", flush=True)
    for name in args.objects:
        print(f"[standin] sensitivity {name}: {json.dumps(sensitivity(name))}", flush=True)
        if OBJECTS[name][0] == "free":
            for level in ("clean", "noisy"):
                for seed in range(args.seeds if level == "noisy" else 1):
                    errors = least_squares(name, level, seed)
                    print(f"[standin] least squares {name} {level} {seed}: {errors}", flush=True)
    seen = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            old = json.loads(line)
            seen.add((old["object"], old["init"], old["level"], old["seed"]))
    jobs = []
    for level in args.levels:
        for init in args.inits:
            if init == "random" and level != "clean":
                continue
            repeats = args.seeds if level == "noisy" or init == "random" else 1
            jobs += [(n, init, level, s) for n in args.objects for s in range(repeats)]
    jobs = [job for job in jobs if job not in seen]
    print(f"[standin] {len(jobs)} fits to run, output {output}", flush=True)
    with ProcessPoolExecutor(args.workers) as pool, output.open("a", encoding="utf-8") as stream:
        for record in pool.map(fit, jobs):
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            errors = record.get("errors", record.get("failed"))
            loss = [record.get(k) for k in ("loss_initial", "loss_final", "heldout_loss")]
            tag = [record[k] for k in ("object", "init", "level", "seed")]
            print(f"[standin] {tag} loss {loss} errors {errors}", flush=True)


if __name__ == "__main__":
    main()
