"""V4: remove the first X reading to cancel constant localization offsets."""
from policy import V3


class V4:
    def __init__(self):
        self.x_at_reset = None
        self.gait = V3()

    def __call__(self, obs):
        if self.x_at_reset is None:
            self.x_at_reset = obs.pose[0]
        pose = obs.pose.copy()
        pose[0] -= self.x_at_reset
        return self.gait(obs._replace(pose=pose))
