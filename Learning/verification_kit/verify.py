"""
verify.py -- check the simulator against analytical solutions, using the CSV that the
website's "Download fields (CSV)" button saves.

    python verify.py poiseuille  tpf_fields.csv  [--U 10 --H 0.2 --mu 0.98 --x 0.6]
    python verify.py order       h20.csv h10.csv h5.csv   [--U 10 --H 0.2 --mu 0.98]
    python verify.py laplace     tpf_fields.csv  [--sigma 50]
    python verify.py sessile     tpf_fields.csv  [--target 60]

Units on the command line: U in mm/s, H and x in mm, mu in mPa.s, sigma in mN/m, target in degrees.
Each mode prints the comparison and saves a PNG next to the CSV.
Needs:  python -m pip install numpy matplotlib
"""
import argparse
import math
import pathlib
import numpy as np
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#76746e"


# --------------------------------------------------------------------------- reading
def load(path):
    """Read the website CSV and rebuild 2D arrays (rows = y, columns = x). Solid cells -> NaN."""
    with open(path) as f:                                    # skip the "# Two-Phase ..." info line
        lines = [ln for ln in f if not ln.startswith("#")]
    d = np.genfromtxt(lines, delimiter=",", names=True)
    xs, ys = np.unique(d["x_mm"]), np.unique(d["y_mm"])
    h = float(np.median(np.diff(xs)))                      # grid spacing, mm
    ix = np.rint((d["x_mm"] - xs[0]) / h).astype(int)
    iy = np.rint((d["y_mm"] - ys[0]) / h).astype(int)
    grid = {}
    for key in ("u_mm_s", "v_mm_s", "p_Pa", "phi", "fluid1_fraction"):
        a = np.full((len(ys), len(xs)), np.nan)
        a[iy, ix] = d[key]
        grid[key] = a
    return xs, ys, h, grid


def save(fig, csv, name):
    csv = pathlib.Path(csv)
    out = csv.with_name(f"{csv.stem}_{name}")                   # e.g. tpf_fields_..._sessile_check.png
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"  plot saved: {out}")


# --------------------------------------------------------------------------- 1. Poiseuille
def poiseuille_errors(csv, U, H, mu, xcut):
    xs, ys, h, g = load(csv)
    i = int(np.argmin(np.abs(xs - xcut)))                       # column nearest the cut line
    u = g["u_mm_s"][:, i]
    ue = 6 * U * (ys / H) * (1 - ys / H)                        # exact parabola, mm/s
    l2 = math.sqrt(np.nansum((u - ue) ** 2) / np.nansum(ue ** 2))
    umax_err = np.nanmax(np.abs(u - ue)) / (1.5 * U)
    j = len(ys) // 2                                            # centreline row
    sel = (xs > 0.3 * xs[-1]) & (xs < 0.7 * xs[-1])             # stay away from inlet/outlet
    slope = np.polyfit(xs[sel], g["p_Pa"][j, sel], 1)[0] * 1e3  # Pa/mm -> Pa/m
    exact = -12 * (mu * 1e-3) * (U * 1e-3) / (H * 1e-3) ** 2    # Pa/m
    return dict(xs=xs, ys=ys, h=h, u=u, ue=ue, xcut=xs[i], l2=l2, umax_err=umax_err,
                p=g["p_Pa"][j, :], slope=slope, exact=exact, dp_err=abs(slope / exact - 1))


def run_poiseuille(a):
    r = poiseuille_errors(a.csv[0], a.U, a.H, a.mu, a.x)
    print(f"Poiseuille flow, grid spacing h = {r['h']*1e3:.2f} um, cut at x = {r['xcut']:.3f} mm")
    print(f"  velocity:  max error = {r['umax_err']*100:.3f} % of u_max,  L2 error = {r['l2']*100:.3f} %")
    print(f"  dp/dx:     simulated = {r['slope']:.1f} Pa/m,  exact = {r['exact']:.1f} Pa/m,  "
          f"error = {r['dp_err']*100:.3f} %")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    yy = np.linspace(0, a.H, 200)
    a1.plot(6 * a.U * (yy / a.H) * (1 - yy / a.H), yy, color=GREY, lw=2, label="exact: 6U(y/H)(1 - y/H)")
    a1.plot(r["u"], r["ys"], "o", color=BLUE, ms=5, label="simulator")
    a1.set_xlabel("u [mm/s]"); a1.set_ylabel("y [mm]"); a1.legend(frameon=False)
    a1.set_title(f"Velocity profile at x = {r['xcut']:.2f} mm", loc="left")
    a2.plot(r["xs"], r["p"], "o", color=BLUE, ms=4, label="simulator (centreline)")
    xm = r["xs"].mean(); pm = np.interp(xm, r["xs"], r["p"])
    a2.plot(r["xs"], pm + r["exact"] * 1e-3 * (r["xs"] - xm), color=GREY, lw=2,
            label=f"exact slope: {r['exact']:.0f} Pa/m")
    a2.set_xlabel("x [mm]"); a2.set_ylabel("p [Pa]"); a2.legend(frameon=False)
    a2.set_title("Pressure along the channel", loc="left")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, a.csv[0], "poiseuille_check.png")


def run_order(a):
    rs = sorted((poiseuille_errors(c, a.U, a.H, a.mu, a.x) for c in a.csv), key=lambda r: -r["h"])
    hs = np.array([r["h"] * 1e3 for r in rs])                 # um
    eu = np.array([r["l2"] * 100 for r in rs]); ep = np.array([r["dp_err"] * 100 for r in rs])
    pu = np.polyfit(np.log(hs), np.log(eu), 1)[0]; pp = np.polyfit(np.log(hs), np.log(ep), 1)[0]
    print("Grid convergence, Poiseuille flow")
    for r, a1, a2 in zip(rs, eu, ep):
        print(f"  h = {r['h']*1e3:5.2f} um:  velocity L2 error = {a1:.4f} %,  dp/dx error = {a2:.4f} %")
    print(f"  observed order:  velocity {pu:.2f},  pressure gradient {pp:.2f}   (2 = second order)")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(hs, eu, "o-", color=BLUE, lw=2, label=f"velocity profile (order {pu:.2f})")
    ax.loglog(hs, ep, "s-", color=ORANGE, lw=2, label=f"pressure gradient (order {pp:.2f})")
    ax.loglog(hs, eu[0] * 0.4 * (hs / hs[0]) ** 2, "--", color=GREY, lw=1, label="slope 2 reference")
    ax.set_xlabel("grid spacing h [um]"); ax.set_ylabel("relative error [%]")
    ax.set_xticks(hs); ax.set_xticklabels([f"{v:g}" for v in hs]); ax.minorticks_off()
    ax.invert_xaxis(); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Error vs grid spacing", loc="left")
    save(fig, a.csv[0], "convergence_check.png")


# --------------------------------------------------------------------------- 2. Laplace pressure
def run_laplace(a):
    xs, ys, h, g = load(a.csv[0])
    w = np.nan_to_num(g["fluid1_fraction"])
    X, Y = np.meshgrid(xs, ys)
    area = w.sum() * h * h                                       # mm^2 of water
    R = math.sqrt(area / math.pi)                                # equivalent radius, mm
    xc, yc = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()    # droplet centre, mm
    r = np.hypot(X - xc, Y - yc)
    p = g["p_Pa"]
    p_in, p_out = np.nanmean(p[r < 0.5 * R]), np.nanmean(p[r > 1.6 * R])
    dp = p_in - p_out
    exact = (a.sigma * 1e-3) / (R * 1e-3)                        # sigma/R, Pa (2D)
    print(f"Static droplet (Laplace pressure), h = {h*1e3:.2f} um")
    print(f"  droplet radius from water area: R = {R*1e3:.1f} um")
    print(f"  pressure inside = {p_in:.1f} Pa, outside = {p_out:.1f} Pa,  jump = {dp:.1f} Pa")
    print(f"  exact sigma/R = {exact:.1f} Pa,  error = {(dp/exact - 1)*100:+.2f} %")
    print(f"  spurious velocity (max |u|) = {np.nanmax(np.hypot(g['u_mm_s'], g['v_mm_s'])):.4f} mm/s")
    j = int(np.argmin(np.abs(ys - yc)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    im = a1.imshow(p, origin="lower", extent=[0, xs[-1] + h / 2, 0, ys[-1] + h / 2], cmap="Blues")
    a1.contour(X, Y, g["phi"], levels=[0], colors="k", linewidths=1)
    fig.colorbar(im, ax=a1, label="p [Pa]"); a1.set_xlabel("x [mm]"); a1.set_ylabel("y [mm]")
    a1.set_title("Pressure field (black = interface)", loc="left")
    a2.plot(xs, p[j, :], "o", color=BLUE, ms=4, label="simulator")
    a2.plot(xs, np.where(np.abs(xs - xc) < R, p_out + exact, p_out), color=GREY, lw=2,
            label=f"exact jump sigma/R = {exact:.0f} Pa")
    a2.set_xlabel("x [mm]"); a2.set_ylabel("p [Pa]"); a2.legend(frameon=False)
    a2.set_title("Pressure across the droplet centre", loc="left")
    a2.spines[["top", "right"]].set_visible(False)
    save(fig, a.csv[0], "laplace_check.png")


# --------------------------------------------------------------------------- 3. Sessile droplet
def run_sessile(a):
    xs, ys, h, g = load(a.csv[0])
    X, Y = np.meshgrid(xs, ys)
    fig, ax = plt.subplots(figsize=(7, 4))
    cs = ax.contour(X, Y, g["phi"], levels=[0], colors="k", linewidths=1.5)
    pts = np.vstack([seg for seg in cs.allsegs[0] if len(seg)])
    pts = pts[pts[:, 1] > 2 * h]                                 # ignore the cells touching the wall
    # least-squares circle:  x^2 + y^2 + D x + E y + F = 0
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    D, E, F = np.linalg.lstsq(A, -(pts[:, 0] ** 2 + pts[:, 1] ** 2), rcond=None)[0]
    xc, yc = -D / 2, -E / 2
    R = math.sqrt(xc ** 2 + yc ** 2 - F)
    theta = math.degrees(math.acos(-yc / R))                     # angle inside the droplet, at y = 0
    W = 2 * math.sqrt(max(R ** 2 - yc ** 2, 0)); Hd = yc + R     # base width and height of the cap
    theta_cap = math.degrees(2 * math.atan(2 * Hd / W))          # same geometry: tan(theta/2) = 2H/W
    print(f"Sessile droplet, h = {h*1e3:.2f} um")
    print(f"  fitted circle: centre y = {yc*1e3:+.1f} um, radius = {R*1e3:.1f} um")
    print(f"  base width W = {W*1e3:.1f} um, height H = {Hd*1e3:.1f} um")
    print(f"  contact angle = {theta:.1f} deg  (cap formula 2*atan(2H/W) = {theta_cap:.1f} deg)")
    if a.target is not None:
        print(f"  prescribed = {a.target:.1f} deg,  difference = {theta - a.target:+.1f} deg")
    t = np.linspace(0, 2 * np.pi, 400)
    cx, cy = xc + R * np.cos(t), yc + R * np.sin(t)
    ax.plot(cx[cy >= 0], cy[cy >= 0], "--", color=ORANGE, lw=1.5, label="fitted circle")
    for s in (-1, 1):                                            # tangent line at each contact point
        x0 = xc + s * W / 2                                      # contact point (x0, 0)
        tx, ty = yc, x0 - xc                                     # perpendicular to the radius = tangent
        if ty < 0:
            tx, ty = -tx, -ty                                    # draw it pointing upward
        n = math.hypot(tx, ty); L = 0.4 * R
        ax.plot([x0, x0 + L * tx / n], [0, L * ty / n], color=BLUE, lw=2,
                label="tangent at contact line" if s < 0 else None)
    ax.axhline(0, color=GREY, lw=2)
    ax.set_aspect("equal"); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_ylim(-0.01, max(Hd * 1.4, 0.05)); ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"Measured contact angle {theta:.1f} deg"
                 + (f" (target {a.target:.0f} deg)" if a.target is not None else ""), loc="left")
    save(fig, a.csv[0], "sessile_check.png")


# --------------------------------------------------------------------------- command line
p = argparse.ArgumentParser(description="Verify simulator output against analytical solutions.")
p.add_argument("case", choices=["poiseuille", "order", "laplace", "sessile"])
p.add_argument("csv", nargs="+")
p.add_argument("--U", type=float, default=10.0, help="mean inlet velocity [mm/s]")
p.add_argument("--H", type=float, default=0.2, help="channel height [mm]")
p.add_argument("--mu", type=float, default=0.98, help="viscosity [mPa.s] (preset fluid is cyclohexane)")
p.add_argument("--x", type=float, default=0.6, help="cut-line position for the profile [mm]")
p.add_argument("--sigma", type=float, default=50.0, help="interfacial tension [mN/m]")
p.add_argument("--target", type=float, default=None, help="prescribed contact angle [deg]")
args = p.parse_args()
{"poiseuille": run_poiseuille, "order": run_order, "laplace": run_laplace, "sessile": run_sessile}[args.case](args)
