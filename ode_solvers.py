"""Numerical solvers for tau*y' + y = x(t), written as y' = (x(t) - y) / tau."""

import numpy as np


def slope(x, y, tau):
    """Right-hand side f(t, y) of y' = (x(t) - y) / tau."""
    return (x - y) / tau


def solve_euler(x_function, t, tau, y0=0.0):
    """Euler's method: one slope per step (error proportional to dt)."""
    y = np.zeros(len(t))
    y[0] = y0
    for n in range(len(t) - 1):
        dt = t[n + 1] - t[n]
        y[n + 1] = y[n] + dt * slope(x_function(t[n]), y[n], tau)
    return y


def solve_rk2(x_function, t, tau, y0=0.0):
    """Second-order Runge-Kutta (improved Euler): average of two slopes (error ~ dt^2)."""
    y = np.zeros(len(t))
    y[0] = y0
    for n in range(len(t) - 1):
        dt = t[n + 1] - t[n]
        s1 = slope(x_function(t[n]), y[n], tau)
        s2 = slope(x_function(t[n + 1]), y[n] + dt * s1, tau)
        y[n + 1] = y[n] + dt * (s1 + s2) / 2
    return y


def solve_rk4(x_function, t, tau, y0=0.0):
    """Fourth-order Runge-Kutta: four slopes per step (error proportional to dt^4)."""
    y = np.zeros(len(t))
    y[0] = y0
    for n in range(len(t) - 1):
        dt = t[n + 1] - t[n]
        x_start = x_function(t[n])
        x_middle = x_function(t[n] + dt / 2)
        x_end = x_function(t[n + 1])
        k1 = slope(x_start, y[n], tau)
        k2 = slope(x_middle, y[n] + dt * k1 / 2, tau)
        k3 = slope(x_middle, y[n] + dt * k2 / 2, tau)
        k4 = slope(x_end, y[n] + dt * k3, tau)
        y[n + 1] = y[n] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


def exact_step(t, tau):
    """Analytical solution for x(t) = 1, y(0) = 0."""
    return 1 - np.exp(-t / tau)


def exact_cosine(t, tau, amplitude, omega):
    """Analytical solution for x(t) = A cos(omega t), y(0) = 0."""
    a = omega * tau
    scale = amplitude / (1 + a**2)
    return scale * (np.cos(omega * t) + a * np.sin(omega * t) - np.exp(-t / tau))
