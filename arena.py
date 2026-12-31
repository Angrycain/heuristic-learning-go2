"""Fixed MuJoCo environment and scoring. Controllers only receive Observations."""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import random
from typing import NamedTuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

DT = 0.004
STEPS = 2500
PULSE_TICKS = 25
GOAL = (2.0, 0.0)
RADIUS = 0.15
LEGS = ("FL", "FR", "RL", "RR")
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Case:
    seed: int
    stress: bool
    x: float
    y: float
    yaw_deg: float
    mu: float
    push_tick: int
    push_N: float


def draw(seed, stress=False):
    rng = random.Random(seed)
    return Case(seed, stress, rng.uniform(-.05, .05), rng.uniform(-.14, .14),
                rng.uniform(-12, 12), rng.uniform(.30, .50) if stress else rng.uniform(.65, 1),
                rng.randint(500, 875), rng.choice((-1, 1)) *
                (rng.uniform(75, 110) if stress else rng.uniform(24, 42)))


class Observation(NamedTuple):
    t: float
    pose: np.ndarray  # xyz, quaternion wxyz
    twist: np.ndarray  # world linear velocity, local angular velocity
    q: np.ndarray
    dq: np.ndarray


def make_model(case):
    root = ET.parse(HERE / "model/go2.xml").getroot()
    # Only the decorative meshes are omitted. Keep all collision and inertial data.
    asset = root.find("asset")
    for mesh in asset.findall("mesh"):
        asset.remove(mesh)
    world = root.find("worldbody")
    for body in world.iter("body"):
        for geom in body.findall("geom[@class='visual']"):
            body.remove(geom)
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05",
                  friction=".8 .005 .0001", condim="3")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (model.nq, model.nv, model.nu, model.opt.timestep) != (19, 18, 12, DT/2):
        raise ValueError("Unexpected model or simulation rate")
    for leg in LEGS:
        # Foot geoms have higher contact priority than the floor.
        model.geom_friction[model.geom(leg).id, 0] = case.mu
    return model


def rollout(case, controller):
    model = make_model(case)
    data = mujoco.MjData(model)
    base = model.body("base").id
    a = math.radians(case.yaw_deg) / 2
    data.qpos[:7] = (case.x, case.y, .321, math.cos(a), 0, 0, math.sin(a))
    data.qpos[7:] = [0, .80, -1.60] * 4
    mujoco.mj_forward(model, data)
    states = np.empty((STEPS + 1, 37))
    commands = np.empty((STEPS, 12))
    low, high = model.actuator_ctrlrange.T
    for k in range(STEPS):
        states[k, :19], states[k, 19:] = data.qpos, data.qvel
        obs = Observation(k*DT, data.qpos[:7].copy(), data.qvel[:6].copy(),
                          data.qpos[7:].copy(), data.qvel[6:].copy())
        tau = np.asarray(controller(obs), dtype=float)
        if tau.shape != (12,) or not np.isfinite(tau).all():
            raise ValueError(f"Invalid torque at tick {k}")
        commands[k] = np.clip(tau, low, high)
        data.ctrl[:] = commands[k]
        pulse = case.push_tick <= k < case.push_tick + PULSE_TICKS
        data.xfrc_applied[base, 1] = case.push_N if pulse else 0.0
        mujoco.mj_step(model, data, nstep=2)
        if abs(data.time - (k+1)*DT) > 1.e-8:
            raise RuntimeError(f"Simulator reset at tick {k}")
    states[-1, :19], states[-1, 19:] = data.qpos, data.qvel
    return states, commands


def metrics(states):
    if states.shape != (STEPS + 1, 37) or not np.isfinite(states).all():
        raise ValueError("Incomplete or nonfinite rollout")
    w, i, j, k = states[:, 3:7].T
    yaw = np.degrees(np.arctan2(2*(w*k+i*j), 1-2*(j*j+k*k)))
    tilt = np.degrees(np.arccos(np.clip(1-2*(i*i+j*j), -1, 1)))
    dist = np.linalg.norm(states[:, :2]-GOAL, axis=1)
    speed = np.linalg.norm(states[:, 19:21], axis=1)
    hold = slice(2250, None)
    values = dict(end_x=states[-1, 0], end_y=states[-1, 1], end_dist=dist[-1],
                  z_min=states[:, 2].min(), tilt_max=tilt.max(),
                  hold_dist=dist[hold].max(), hold_yaw=np.abs(yaw[hold]).max(),
                  hold_speed=speed[hold].max())
    failures = [key for key, fail in (
        ("height", values["z_min"] < .18), ("tilt", values["tilt_max"] > 40),
        ("distance", values["hold_dist"] > RADIUS), ("yaw", values["hold_yaw"] > 12),
        ("speed", values["hold_speed"] > .10)) if fail]
    return dict(ok=not failures, failure="+".join(failures), **{k: float(v) for k, v in values.items()})


def score(case, controller):
    states, commands = rollout(case, controller)
    digest = hashlib.sha256(states.astype("<f8").tobytes() + commands.astype("<f8").tobytes())
    return dict(**asdict(case), **metrics(states), trace_sha256=digest.hexdigest()), states, commands
