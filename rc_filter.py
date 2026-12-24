"""RC low-pass filter: tau*y' + y = x(t)."""
import numpy as np


def solve_rc_ode(x_samples, dt, tau, y0=0.0):
    """
    Solves tau * dy/dt + y = x(t) with initial condition y(0) = y0
    using exact step-invariant (Zero-Order Hold) integration over each sample interval dt,
    which matches the exact analytical solution for piecewise-constant inputs.
    """
    x_samples = np.asarray(x_samples, dtype=float)
    N = len(x_samples)
    t = np.arange(N) * dt
    y = np.zeros(N, dtype=float)
    y[0] = y0

    decay = np.exp(-dt / tau)
    for n in range(N - 1):
        # Analytical update over [t_n, t_{n+1}] assuming x(t) = x[n]
        y[n + 1] = y[n] * decay + x_samples[n] * (1.0 - decay)

    return t, y
