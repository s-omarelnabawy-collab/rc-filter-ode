# RC Filter: Solving an ODE Step by Step

An RC low-pass filter follows one equation, `τy′ + y = x(t)`. This project solves it with Euler, RK2 and RK4, checks each against the exact answer, then uses it to quiet a 2000 Hz tone hidden under a signal.

![Euler and RK2 stepping along the exact charging curve](docs/demo.gif)

## Results

**A better method pays off quickly.** Largest error on a 2000 Hz cosine:

| Step size | Euler | RK2 | RK4 |
| --- | ---: | ---: | ---: |
| τ/4 | 2.7 × 10⁻² | 3.7 × 10⁻³ | 3.8 × 10⁻⁶ |
| τ/16 | 6.1 × 10⁻³ | 2.2 × 10⁻⁴ | 1.8 × 10⁻⁸ |
| τ/128 | 7.5 × 10⁻⁴ | 3.3 × 10⁻⁶ | 4.5 × 10⁻¹² |
| Measured order | 1.0 | 2.0 | 4.0 |

![Error against step size](docs/error_vs_step.png)

**The filter weakens the tone but does not remove it.** At 2000 Hz with τ = 2/8000 s, the RC equation predicts a gain of 0.30. The simulation gives 0.34, because each input sample is held constant until the next one. A 4-sample moving average removes this tone completely.

![Gain of the RC filter and the moving average](docs/gain.png)

## Run it

```powershell
git clone https://github.com/s-omarelnabawy-collab/rc-filter-ode.git
cd rc-filter-ode
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe compare.py
```

| File | Purpose |
| --- | --- |
| `ode_solvers.py` | Euler, RK2, RK4 and the exact solutions |
| `rc_filter.py` | Exact update for an input held constant between samples |
| `compare.py` | Runs every comparison and draws the figures |
| `signals.py` | Generates the speech-like test signal and measures results |
| `test_solvers.py` | Checks each solver's order of accuracy |
| `animate.py` | Draws the animation above |
| `matlab_ode45_check.m` | The same equation in MATLAB with `ode45` |

Run the tests with `python -m unittest`.

## Context

Based on a differential equations course project at Zewail City.
