"""Boundaries, mechanics and reproducibility checks using development cases only."""
from dataclasses import replace
import math
import unittest

import numpy as np

from arena import DT, STEPS, draw, make_model, metrics, rollout, score
from policy import V0, V3


class Rules(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((STEPS+1, 37))
        self.data[:, [0, 2, 3]] = (2., .30, 1.)

    def test_window(self):
        self.data[2249, 19] = 1.
        self.data[2250, 19] = .10
        self.data[2500, 1] = .15
        self.assertTrue(metrics(self.data)["ok"])
        self.data[2250, 19] = .100001
        self.data[2500, 1] = .150001
        self.assertEqual(metrics(self.data)["failure"], "distance+speed")

    def test_angles(self):
        self.data[0, 2] = .179
        a = math.radians(41)/2
        self.data[1, 3:7] = [math.cos(a), math.sin(a), 0, 0]
        b = math.radians(-13)/2
        self.data[2250, 3:7] = [math.cos(b), 0, 0, math.sin(b)]
        self.assertEqual(metrics(self.data)["failure"], "height+tilt+yaw")

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            metrics(self.data[:-1])
        self.data[40, 4] = np.nan
        with self.assertRaises(ValueError):
            metrics(self.data)


class Simulation(unittest.TestCase):
    def test_mechanics(self):
        c = draw(9)
        m = make_model(c)
        self.assertEqual((m.nu, m.nq, m.nv), (12, 19, 18))
        self.assertEqual(m.opt.timestep, DT/2)
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 13))
        for name in ("FL", "FR", "RL", "RR"):
            self.assertEqual(m.geom_friction[m.geom(name).id, 0], c.mu)
        with self.assertRaises(ValueError):
            rollout(c, lambda obs: np.zeros(11))

    def test_pair_and_pulse(self):
        c = draw(0)
        a, first, commands = score(c, V3())
        b, second, _ = score(c, V3())
        self.assertEqual(a, b)
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue((abs(commands) <= make_model(c).actuator_ctrlrange[:, 1]).all())
        self.assertTrue(a["ok"])
        self.assertFalse(score(c, V0())[0]["ok"])
        nopush, _ = rollout(replace(c, push_N=0.), V3())
        self.assertTrue(np.array_equal(nopush[:c.push_tick+1], first[:c.push_tick+1]))
        self.assertNotEqual(nopush[c.push_tick+1, 20], first[c.push_tick+1, 20])


if __name__ == "__main__":
    unittest.main()
