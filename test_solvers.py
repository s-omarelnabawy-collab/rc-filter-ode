import unittest

import numpy as np

from ode_solvers import exact_cosine, exact_step, solve_euler, solve_rk2, solve_rk4
from rc_filter import solve_rc_ode
from signals import max_error

TAU = 2 / 8000


def cosine_error(solver, division):
    omega = 2 * np.pi * 2000
    t = np.arange(12 * division + 1) * TAU / division
    y = solver(lambda time: 0.15 * np.cos(omega * time), t, TAU)
    return max_error(y, exact_cosine(t, TAU, 0.15, omega))


class SolverTests(unittest.TestCase):
    def test_order_of_accuracy(self):
        for solver, order in ((solve_euler, 1), (solve_rk2, 2), (solve_rk4, 4)):
            measured = np.log2(cosine_error(solver, 64) / cosine_error(solver, 128))
            self.assertAlmostEqual(measured, order, delta=0.15)

    def test_exact_update_matches_step_response(self):
        dt = TAU / 2
        t, y = solve_rc_ode(np.ones(50), dt, TAU)
        self.assertLess(max_error(y, exact_step(t, TAU)), 1e-14)


if __name__ == "__main__":
    unittest.main()
