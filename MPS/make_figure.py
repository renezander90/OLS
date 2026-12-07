"""Figure: GOLS vs fixed-tau linear ITE on the 8x8 XXZ model, extrapolated in the bond dimension.

    python make_figure.py [--data data_gols_8x8.csv] [--out fig_gols_8x8]

Needs only numpy and matplotlib; all numbers come from the CSV (see export_data.py for its origin).
Solid lines: energy difference extrapolated to chi -> infinity, shaded band = extrapolation-model
uncertainty. Dashed lines: the raw chi = 1024 data. Dash-dot line and grey band: approximate first
excited energy E1 - E0 +- sigma.

Extrapolation at every step K, from dE(chi) at chi = 128, 256, 512, 1024:
  A: dE_inf + a chi^-b fitted to all bond dimensions (central value)
  B: the same power law through the three largest chi
  C: straight line in 1/chi through the two largest chi
error = max(|A - B|, |A - C|). (The chi -> infinity limit is the untruncated filtered state, not an
eigenstate, so extrapolation in the energy variance does not apply.)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

TAUS = ["0.01", "0.03", "0.1", "0.3", "1.0"]
PANELS = [("singlet", "Singlet"), ("dmrg", "DMRG warm start")]
FLOOR = 1e-3   # accuracy of the reference E0 (~1e-3): extrapolations reaching it (or below 0) are drawn here


def read_csv(path):
    meta, rows = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "=" in line and line[2:].split("=")[0].strip().replace("_", "").isalnum():
                    key, val = line[2:].split("=", 1)
                    meta[key.strip()] = val.split()[0]
                continue
            if line.startswith("init,"):
                continue
            init, curve, chi, K, tau, energy, dE, fid = line.strip().split(",")
            rows.append((init, curve, int(chi), int(K), float(dE)))
    return meta, rows


def series(rows, init, curve):
    """-> chis (sorted), array dE[chi_index, K]"""
    sel = [r for r in rows if r[0] == init and r[1] == curve]
    chis = sorted({r[2] for r in sel})
    nK = min(max(r[3] for r in sel if r[2] == c) + 1 for c in chis)
    dE = np.full((len(chis), nK), np.nan)
    for _, _, chi, K, v in sel:
        if K < nK:
            dE[chis.index(chi), K] = v
    return np.array(chis, float), dE


def powerlaw_fit(chis, y):
    """least squares y = c + a chi^-b over a grid of b > 0 -> c"""
    best = None
    for b in np.linspace(0.2, 6.0, 581):
        X = np.column_stack([np.ones_like(chis), chis ** -b])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((X @ coef - y) ** 2))
        if best is None or rss < best[1]:
            best = (coef[0], rss)
    return best[0]


def extrapolate(chis, y):
    A = powerlaw_fit(chis, y)
    alts = [powerlaw_fit(chis[-3:], y[-3:])] if len(chis) >= 3 else []
    x1, x2 = 1 / chis[-2], 1 / chis[-1]
    alts.append(y[-1] - (y[-2] - y[-1]) / (x1 - x2) * x2)
    return A, max(abs(A - x) for x in alts)


def set_log_yticks(ax, n_target=3):
    """About `n_target` labelled major ticks at round mantissas; unlabelled minor ticks at the others."""
    lo, hi = ax.get_ylim()
    exps = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    def in_range(mants):
        return [m * 10.0**e for e in exps for m in mants if lo <= m * 10.0**e <= hi]
    mantissa_sets = [(1,), (1, 3), (1, 2, 5), (1, 2, 3, 5), (1, 2, 3, 5, 7),
                     (1, 2, 3, 4, 5, 6, 8), range(1, 10)]
    options = [in_range(s) for s in mantissa_sets]
    major = min(options, key=lambda t: (abs(len(t) - n_target), -len(t)))
    minor = [t for t in in_range(range(1, 10)) if not np.isclose(major, t).any()]
    def fmt(y, _):
        e = int(np.floor(np.log10(y) + 1e-9))
        m = int(round(y / 10.0**e))
        return rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times10^{{{e}}}$"
    ax.yaxis.set_major_locator(ticker.FixedLocator(major))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(fmt))
    ax.yaxis.set_minor_locator(ticker.FixedLocator(minor))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylim(lo, hi)


def label_hline(ax, line, text, placed, pad=3, **text_kw):
    """Write `text` just above or below the horizontal `line`, at a spot that overlaps no curve."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    # all other lines of the axis, densely sampled in display coordinates
    s = np.linspace(0.0, 1.0, 40)[None, :, None]
    pts = []
    for ln in ax.get_lines():
        if ln is line:
            continue
        p = ln.get_transform().transform(np.asarray(ln.get_xydata(), dtype=float))
        pts.append((p[:-1, None, :] + (p[1:] - p[:-1])[:, None, :] * s).reshape(-1, 2))
    pts = np.vstack(pts)
    y = line.get_ydata()[0]
    x0, x1 = ax.get_xlim()
    candidates = [(f, va) for f in (0.98, 0.02, 0.5, 0.3, 0.7, 0.15, 0.85)
                  for va in ("bottom", "top")]   # bottom = text above the line
    for f, va in candidates:
        ha = "right" if f > 0.9 else ("left" if f < 0.1 else "center")
        t = ax.annotate(text, xy=(x0 + f * (x1 - x0), y), xytext=(0, pad if va == "bottom" else -pad),
                        textcoords="offset points", ha=ha, va=va, **text_kw)
        bb = t.get_window_extent(renderer)
        bbx = bb.expanded(1.06, 1.2)
        inside = axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1
        hits = ((pts[:, 0] >= bbx.x0) & (pts[:, 0] <= bbx.x1) &
                (pts[:, 1] >= bbx.y0) & (pts[:, 1] <= bbx.y1)).any()
        if inside and not hits and not any(bbx.overlaps(b) for b in placed):
            placed.append(bbx)
            return t
        t.remove()
    f, va = candidates[0]  # nothing is free: fall back to the first choice
    return ax.annotate(text, xy=(x0 + f * (x1 - x0), y), xytext=(0, pad), textcoords="offset points",
                       ha="right", va=va, **text_kw)


def run_param_rc(fontsize=30):
    plt.rcParams.update({
        'axes.labelsize': fontsize,
        'axes.titlesize': fontsize,
        'xtick.labelsize': 0.9 * fontsize,
        'ytick.labelsize': 0.9 * fontsize,
        'font.size': fontsize,
        'savefig.dpi': 75,
        'lines.linewidth': 2.0,
        'lines.markersize': 8,
        'legend.fontsize': fontsize,
        'legend.labelspacing': .3,
        'legend.columnspacing': .3,
        'legend.handletextpad': .1,
        'text.usetex': False,                 # <- use mathtext, no LaTeX needed
        'mathtext.fontset': 'stix',
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    })


def main():
    here = Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(here / "data_gols_8x8.csv"))
    ap.add_argument("--out", default=str(here / "fig_gols_8x8"))
    args = ap.parse_args()
    meta, rows = read_csv(args.data)
    out_path = args.out

    run_param_rc()

    gols_color = plt.cm.Blues(1.0)
    tau_colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(TAUS)))
    curves = [(f"tau{t}", rf"$r = {1 / float(t):.3g}$", tau_colors[i], 1.5) for i, t in enumerate(TAUS)]   # r = 1/tau
    curves.append(("gols", "GOLS", gols_color, 2.5))

    gap = float(meta["E1"]) - float(meta["E0"])        # approximate lambda_1 - lambda_0
    sigma = float(meta["E1_sigma"])                    # an eigenvalue lies within gap +- sigma
    gap_color = "0.3"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    gap_lines = {}
    print("dE at K = 10 and K = 50: extrapolated +- error  [chi = 1024]")
    for ax, (init, title) in zip(axes, PANELS):
        for curve, label, color, lw in curves:
            chis, dE = series(rows, init, curve)
            ext = np.array([extrapolate(chis, dE[:, k]) for k in range(dE.shape[1])])
            c, e = ext[:, 0], ext[:, 1]
            K = np.arange(len(c))
            ax.plot(K, np.clip(c, FLOOR, None), color=color, linewidth=lw, label=label)
            ax.fill_between(K, np.clip(c - e, FLOOR, None), np.clip(c + e, FLOOR, None), color=color, alpha=0.18, lw=0)
            ax.plot(K, dE[-1], color=color, linewidth=1.2, linestyle="--")
            print(f"  {init:8s} {curve:8s} K=10: {c[10]:.4f} +- {e[10]:.4f} [{dE[-1, 10]:.4f}]   "
                  f"K=50: {c[-1]:.4f} +- {e[-1]:.4f} [{dE[-1, -1]:.4f}]")
        # lambda_1 - lambda_0 as a horizontal line (labelled on the axes, not in the legend), +- sigma band
        gap_lines[ax] = ax.axhline(gap, color=gap_color, linestyle="-.", linewidth=2.0, zorder=1)
        ax.axhspan(gap - sigma, gap + sigma, color="0.5", alpha=0.15, lw=0, zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Iterations")
        ax.set_yscale("log")
        ax.set_ylim(bottom=FLOOR)
        # X-axis: tick every 10 iterations
        ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
        ax.set_xlim(0, 50)
        # Y-axis: ~3 labelled ticks + minor ticks, whatever the data range
        set_log_yticks(ax)
    axes[0].plot([], [], color="0.3", linewidth=1.2, linestyle="--", label=rf"$\chi = {int(chis[-1])}$")
    axes[0].set_ylabel("Difference to ground energy")

    handles, labels = axes[0].get_legend_handles_labels()
    # Add a single horizontal legend below both subplots
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.05),   # Centered horizontally, placed below the figure
        ncol=len(labels),             # Display all items in 1 horizontal row
        frameon=True
    )
    plt.tight_layout()

    # Label lambda_1 - lambda_0 next to the line (after tight_layout, so the final geometry is used)
    for ax in axes:
        label_hline(ax, gap_lines[ax], r"$\lambda_1 - \lambda_0$", [], color=gap_color, fontsize=26)

    for ext in ("pdf", "png"):
        fig.savefig(f"{out_path}.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {out_path}.pdf/.png")


if __name__ == "__main__":
    main()
