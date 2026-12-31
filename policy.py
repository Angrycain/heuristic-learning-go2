"""All locomotion logic. Torques are for this MuJoCo model only."""
from math import acos, atan2, cos, hypot, pi, sin

import numpy as np


def clamp(x, low, high):
    return max(low, min(high, x))


def trot(obs, forward, blend):
    # Alternating diagonals. Stance sweeps front to back, swing clears the ground.
    frequency, duty = 2.5, .60
    targets = []
    for phase in (0., .5, .5, 0.):
        p = ((obs.t - .5)*frequency + phase) % 1
        if p < duty:
            sweep = .5 - p/duty
            lift = 0.
        else:
            s = (p-duty)/(1-duty)
            sweep = -.5*cos(pi*s)
            lift = .055*sin(pi*s)**2
        x = blend * forward * duty/frequency * sweep
        down = .297 - blend * lift
        angle = acos(clamp(hypot(x, down)/.426, 0., 1.))
        targets.extend((0., angle - atan2(x, down), -2*angle))
    return 85*(np.asarray(targets) - obs.q) - 1.5*obs.dq


class V0:
    """Clocked gait. No correction for actual heading, drift or distance."""
    def __call__(self, obs):
        envelope = clamp(min(obs.t - .5, 5.3 - obs.t)/.35, 0., 1.)
        return trot(obs, .45, envelope)


POLICIES = {"V0": V0}
