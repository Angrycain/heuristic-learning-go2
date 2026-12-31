"""All locomotion logic. Torques are for this MuJoCo model only."""
from math import acos, atan2, cos, hypot, pi, sin, sqrt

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


class V1:
    """Increase swing clearance and track joint velocity as well as position."""
    def __init__(self):
        self.previous = None

    def feet(self, obs, forward, blend, left=0., turn=0.):
        frequency, duty = 2.4, .5
        targets = []
        for phase, front, side in ((0., 1, 1), (.5, 1, -1), (.5, -1, 1), (0., -1, -1)):
            p = ((obs.t - .5)*frequency + phase) % 1
            if p < duty:
                sweep, lift = .5 - p/duty, 0.
            else:
                s = (p-duty)/(1-duty)
                sweep, lift = -.5*cos(pi*s), .075*sin(pi*s)**2
            # Project the requested planar twist onto each foot.
            x = blend * (forward - turn*side*.142) * duty/frequency * sweep
            y = blend * (left + turn*front*.1934) * duty/frequency * sweep
            down = .297 - blend * lift
            offset = side*.0955
            abduction = 0.
            if y != 0.:
                # Undo the hip's roll about X, including the lateral thigh offset.
                vertical = sqrt(down*down + (offset+y)**2 - offset**2)
                abduction = atan2(offset+y, down) - atan2(offset, vertical)
                down = vertical
            angle = acos(clamp(hypot(x, down)/.426, 0., 1.))
            targets.extend((abduction, angle - atan2(x, down), -2*angle))
        return np.asarray(targets)

    def track(self, obs, targets):
        velocity = 0. if self.previous is None else (targets - self.previous)/.004
        self.previous = targets
        # 2 N m s/rad passive joint damping in this model.
        return 140*(targets - obs.q) + 1.5*(velocity - obs.dq) + 2.*velocity

    def __call__(self, obs):
        envelope = clamp(min(obs.t - .5, 5.3 - obs.t)/.35, 0., 1.)
        return self.track(obs, self.feet(obs, .45, envelope))


class V2(V1):
    """Calibrate speed and duration, still with no pose feedback."""
    def __call__(self, obs):
        envelope = clamp(min(obs.t - .5, 7.7 - obs.t)/.35, 0., 1.)
        return self.track(obs, self.feet(obs, .62, envelope))


class V3(V1):
    """Use current heading and planar position for steering and braking."""
    def __init__(self):
        super().__init__()
        self.stopped = None

    def __call__(self, obs):
        x, y, _, w, i, j, k = obs.pose
        heading = atan2(2*(w*k+i*j), 1-2*(j*j+k*k))
        vx = clamp(3.*(2.-x), -.30, .62)
        vy = clamp(-2.5*y, -.26, .26)
        forward = vx*cos(heading) + vy*sin(heading)
        left = -vx*sin(heading) + vy*cos(heading)
        turn = clamp(-3.*heading, -.70, .70)
        if self.stopped is None and hypot(2.-x, y) < .055 and abs(heading) < .12:
            self.stopped = obs.t
        blend = clamp((obs.t - .5)/.35, 0., 1.)
        if self.stopped is not None:
            blend = clamp(1. - (obs.t-self.stopped)/.35, 0., 1.)
        return self.track(obs, self.feet(obs, forward, blend, left, turn))


POLICIES = {"V0": V0, "V1": V1, "V2": V2, "V3": V3}
