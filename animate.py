"""Draw docs/demo.gif: Euler and RK2 stepping along the exact step response."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from ode_solvers import exact_step, solve_euler, solve_rk2

SURFACE, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
BLUE, ORANGE = "#338ced", "#e76624"
STEPS, FRAMES_PER_STEP, HOLD = 8, 7, 24


def main():
    t = np.arange(STEPS + 1) / 2  # step size h = tau / 2, with tau = 1
    fine = np.linspace(0, t[-1], 400)
    paths = [(solve_euler(lambda _: 1.0, t, 1.0), ORANGE, "o", "Euler"),
             (solve_rk2(lambda _: 1.0, t, 1.0), BLUE, "s", "RK2")]

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained", facecolor=SURFACE)
    ax.set(facecolor=SURFACE, xlim=(-0.05, t[-1] + 0.1), ylim=(0, 1.08))
    ax.set_title("Charging an RC circuit: two solvers chase the exact answer",
                 loc="left", color=INK, fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (in time constants)", color=MUTED)
    ax.set_ylabel("Output", color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.plot(fine, exact_step(fine, 1.0), color=MUTED, linewidth=2, label="Exact")
    artists = [(ax.plot([], [], color=c, linewidth=2)[0],
                ax.plot([], [], m, color=c, markersize=8, markeredgecolor=SURFACE, label=n)[0], y)
               for y, c, m, n in paths]
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=11)
    note = ax.text(0.03, 0.93, "", transform=ax.transAxes, color=INK, fontsize=11, va="top")

    def draw(frame):
        position = min(frame / FRAMES_PER_STEP, STEPS)
        done = int(position)
        for line, dots, y in artists:
            x_now, y_now = position / 2, np.interp(position / 2, t, y)
            line.set_data(np.append(t[: done + 1], x_now), np.append(y[: done + 1], y_now))
            dots.set_data(t[: done + 1], y[: done + 1])
        errors = [abs(y[: done + 1] - exact_step(t[: done + 1], 1.0)).max() for _, _, y in artists]
        note.set_text(f"Largest error so far\nEuler  {errors[0]:.3f}\nRK2    {errors[1]:.3f}")

    animation = FuncAnimation(fig, draw, frames=STEPS * FRAMES_PER_STEP + HOLD)
    output = Path(__file__).with_name("docs") / "demo.gif"
    output.parent.mkdir(exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=14), dpi=100)


if __name__ == "__main__":
    main()
