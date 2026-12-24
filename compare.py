"""Compare ways of solving tau*y' + y = x(t), and compare the ODE with the digital filter."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ode_solvers import exact_cosine, exact_step, solve_euler, solve_rk2, solve_rk4
from rc_filter import solve_rc_ode
from signals import make_voice, max_error, moving_average, rms, tone_amplitude

FIGURES = Path(__file__).with_name("docs")
FREQUENCY = 2000
TONE_AMPLITUDE = 0.15
START = 64


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150)


def new_plot(xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    return fig, ax


def compare_step(tau, dt):
    """Test 1: unit step, where the exact answer is known."""
    print("\n=== 1. Unit step, dt = tau/2 ===")
    t = np.arange(13) * dt
    step = lambda time: 1.0
    solutions = {
        "Euler": solve_euler(step, t, tau),
        "RK2": solve_rk2(step, t, tau),
        "RK4": solve_rk4(step, t, tau),
        "Exact update (rc_filter)": solve_rc_ode(np.ones(len(t)), dt, tau)[1],
    }
    for name, y in solutions.items():
        print(f"{name:26s} max error {max_error(y, exact_step(t, tau)):.2e}")

    fig, ax = new_plot("Time (ms)", "Output y(t)", "Step response, dt = tau/2")
    fine = np.linspace(0, t[-1], 400)
    ax.plot(fine * 1000, exact_step(fine, tau), "k-", label="Analytical")
    ax.plot(t * 1000, solutions["Euler"], "o--", label="Euler")
    ax.plot(t * 1000, solutions["RK2"], "s--", label="RK2")
    ax.plot(t * 1000, solutions["RK4"], "x", markersize=9, markeredgewidth=2, label="RK4")
    ax.legend()
    save(fig, "step_response.png")


def compare_step_size(tau):
    """Test 2: 2000 Hz cosine, error against the analytical solution for smaller dt."""
    print("\n=== 2. 2000 Hz cosine: error against step size ===")
    omega = 2 * np.pi * FREQUENCY
    cosine = lambda time: TONE_AMPLITUDE * np.cos(omega * time)
    divisions = np.array([4, 8, 16, 32, 64, 128])
    solvers = {"Euler": solve_euler, "RK2": solve_rk2, "RK4": solve_rk4}
    errors = {name: [] for name in solvers}
    for division in divisions:
        t = np.arange(12 * division + 1) * tau / division
        exact = exact_cosine(t, tau, TONE_AMPLITUDE, omega)
        for name, solver in solvers.items():
            errors[name].append(max_error(solver(cosine, t, tau), exact))
        print(f"dt = tau/{division:<4d}", "  ".join(f"{name} {e[-1]:.2e}" for name, e in errors.items()))

    fig, ax = new_plot("Step size dt / tau", "Maximum error", "Error against step size")
    for (name, values), style in zip(errors.items(), ("o-", "s-", "^-")):
        order = np.log2(values[-2] / values[-1])
        print(f"{name} measured order: {order:.2f}")
        ax.loglog(1 / divisions, values, style, label=f"{name} (order {order:.1f})")
    ax.legend()
    save(fig, "error_vs_step.png")


def compare_gain(tone, tau, fs):
    """Test 3: how much of the 2000 Hz tone does each system leave?"""
    print("\n=== 3. Gain at 2000 Hz ===")
    omega = 2 * np.pi * FREQUENCY
    stop = len(tone)
    amplitude_in = tone_amplitude(tone, fs, FREQUENCY, START, stop)
    ode_tone = solve_rc_ode(tone, 1 / fs, tau)[1]
    digital_tone = moving_average(tone)

    decay = np.exp(-1 / (fs * tau))
    print(f"ODE formula 1/sqrt(1 + (w tau)^2)    : {1 / np.sqrt(1 + (omega * tau) ** 2):.4f}")
    print(f"ODE formula with input held per sample: {(1 - decay) / abs(np.exp(1j * omega / fs) - decay):.4f}")
    print(f"ODE measured                          : {tone_amplitude(ode_tone, fs, FREQUENCY, START, stop) / amplitude_in:.4f}")
    print(f"Digital filter measured               : {tone_amplitude(digital_tone, fs, FREQUENCY, START, stop) / amplitude_in:.4f}")

    f = np.linspace(0, fs / 2, 801)
    digital_gain = abs(np.exp(-2j * np.pi * np.outer(f, np.arange(4)) / fs).sum(axis=1)) / 4
    fig, ax = new_plot("Frequency (Hz)", "Gain", "Gain of the ODE and the digital filter")
    ax.plot(f, 1 / np.sqrt(1 + (2 * np.pi * f * tau) ** 2), label="ODE (first-order low-pass)")
    ax.plot(f, digital_gain, label="Digital filter (4-point average)")
    ax.axvline(FREQUENCY, color="gray", linestyle="--", label="Added tone, 2000 Hz")
    ax.legend()
    save(fig, "gain.png")

    n = np.arange(START, START + 24)
    fig, ax = new_plot("Time (ms)", "Amplitude", "2000 Hz tone after each system")
    ax.plot(n / fs * 1000, tone[n], "o-", color="lightgray", label="Input tone")
    ax.plot(n / fs * 1000, ode_tone[n], "s-", label="After the ODE")
    ax.plot(n / fs * 1000, digital_tone[n], "x--", label="After the digital filter")
    ax.set_ylim(-0.17, 0.27)
    ax.legend(loc="upper right")
    save(fig, "tone_after.png")


def compare_audio(noisy, digital, tau, fs):
    """Test 4: the solvers and the digital filter on the noisy audio."""
    print("\n=== 4. Noisy audio ===")
    dt = 1 / fs
    exact = solve_rc_ode(noisy, dt, tau)[1]
    solvers = {"Euler": solve_euler, "RK2": solve_rk2, "RK4": solve_rk4}
    held = {name: np.zeros(len(noisy)) for name in solvers}
    for n in range(len(noisy) - 1):
        hold = lambda time, value=noisy[n]: value  # input stays constant during one sample
        for name, solver in solvers.items():
            y = held[name]
            y[n + 1] = solver(hold, np.array([0, dt]), tau, y[n])[1]
    for name, y in held.items():
        print(f"{name:5s} against exact update, max error: {max_error(y, exact):.2e}")
    print(f"ODE against digital filter: RMS {rms(exact - digital):.4f}, max {max_error(exact, digital):.4f}")
    print(f"Digital filter output RMS for scale: {rms(digital):.4f}")


def main():
    clip, fs = make_voice()
    tau, dt = 2 / fs, 1 / fs
    tone = TONE_AMPLITUDE * np.cos(2 * np.pi * FREQUENCY * np.arange(len(clip)) / fs)
    noisy = clip + tone
    digital = moving_average(noisy)

    compare_step(tau, dt)
    compare_step_size(tau)
    compare_gain(tone, tau, fs)
    compare_audio(noisy, digital, tau, fs)
    print("\nFigures saved in:", FIGURES)


if __name__ == "__main__":
    main()
    plt.show()
