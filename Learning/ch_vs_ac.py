"""
Allen–Cahn vs Cahn–Hilliard phase separation on a 2D grid (dimensionless).
Same physics as the widget: start from small random noise around a mean phi,
then watch water (phi = -1) and cyclohexane (phi = +1) separate.

Run:   python ch_vs_ac.py            -> live animation window
       python ch_vs_ac.py --save     -> writes ch_vs_ac.gif instead
Needs: pip install numpy matplotlib
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---- parameters (dimensionless) ------------------------------------------
N = 96            # grid is N x N cells
eps = 1.0         # interface thickness
h = 1.0           # grid spacing
dt = 0.01       # time step (Cahn–Hilliard needs it small: try 0.05 to see it blow up)
mean_phi = 0   # average composition: negative = water-rich
steps_per_frame = 60
frames = 250
M = 1         # mobility (Cahn–Hilliard only)
rng = np.random.default_rng(seed=1)
phi0 = mean_phi + 0.05 * (2 * rng.random((N, N)) - 1)
A = phi0.copy()   # Allen–Cahn field
C = phi0.copy()   # Cahn–Hilliard field


def lap(f):
    """5-point Laplacian with periodic (wrap-around) edges -- the same stencil as the solver."""
    return (np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) + np.roll(f, -1, 1) - 4 * f) / h**2


def chem_pot(f):
    """psi = -eps^2 lap(phi) + phi^3 - phi   (the chemical potential)."""
    return -eps**2 * lap(f) + f**3 - f


def step_ac(f):
    return f - dt * chem_pot(f)          # each cell changes on its own (NOT conservative)


def step_ch(f):
    return f + dt * M*lap(chem_pot(f))     # phi only flows between cells (conservative)


# ---- figure ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
kw = dict(cmap="coolwarm", vmin=-1, vmax=1, interpolation="bilinear")
imA = axes[0].imshow(A, **kw)
imC = axes[1].imshow(C, **kw)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
titleA = axes[0].set_title("")
titleC = axes[1].set_title("")
time_text = fig.suptitle("")
fig.colorbar(imC, ax=axes, shrink=0.8, label="phi  (-1 water, +1 cyclohexane)")


def update(frame):
    global A, C
    for _ in range(steps_per_frame):
        A = step_ac(A)
        C = step_ch(C)
    imA.set_data(A); imC.set_data(C)
    titleA.set_text(f"Allen–Cahn   mean phi = {A.mean():+.3f}")
    titleC.set_text(f"Cahn–Hilliard   mean phi = {C.mean():+.3f}")
    time_text.set_text(f"t = {(frame + 1) * steps_per_frame * dt:.1f}")
    return imA, imC, titleA, titleC, time_text


anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=False)

if "--save" in sys.argv:
    anim.save("ch_vs_ac.gif", writer=PillowWriter(fps=25))
    print("saved ch_vs_ac.gif")
else:
    plt.show()
