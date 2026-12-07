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


def main():
    here = Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(here / "data_gols_8x8.csv"))
    ap.add_argument("--out", default=str(here / "fig_gols_8x8"))
    args = ap.parse_args()
    meta, rows = read_csv(args.data)

    blues = plt.cm.Blues(np.linspace(0.3, 0.75, len(TAUS)))
    curves = [(f"tau{t}", rf"$\tau = {t}$", blues[i], 1.0) for i, t in enumerate(TAUS)]
    curves.append(("gols", "GOLS", "#08306b", 1.4))

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.5))
    print("dE at K = 10 and K = 50: extrapolated +- error  [chi = 1024]")
    for ax, (init, title) in zip(axes, PANELS):
        for curve, label, color, lw in curves:
            chis, dE = series(rows, init, curve)
            ext = np.array([extrapolate(chis, dE[:, k]) for k in range(dE.shape[1])])
            c, e = ext[:, 0], ext[:, 1]
            K = np.arange(len(c))
            ax.plot(K, np.clip(c, FLOOR, None), color=color, lw=lw, label=label)
            ax.fill_between(K, np.clip(c - e, FLOOR, None), np.clip(c + e, FLOOR, None), color=color, alpha=0.18, lw=0)
            ax.plot(K, dE[-1], color=color, lw=0.9, ls="--")
            print(f"  {init:8s} {curve:8s} K=10: {c[10]:.4f} +- {e[10]:.4f} [{dE[-1, 10]:.4f}]   "
                  f"K=50: {c[-1]:.4f} +- {e[-1]:.4f} [{dE[-1, -1]:.4f}]")
        # approximate first excited energy, +- sigma (an eigenvalue lies in this band)
        gap = float(meta["E1"]) - float(meta["E0"])
        sigma = float(meta["E1_sigma"])
        ax.axhline(gap, color="0.35", ls="-.", lw=0.9, label=r"$E_1-E_0$")
        ax.axhspan(gap - sigma, gap + sigma, color="0.5", alpha=0.15, lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(bottom=FLOOR)
        ax.set_xlim(0, 50)
        ax.set_xticks(np.arange(0, 51, 10))
        ax.set_title(title)
        ax.set_xlabel("Iterations")
    axes[0].plot([], [], color="0.3", lw=0.9, ls="--", label=rf"$\chi = {int(chis[-1])}$")
    axes[0].set_ylabel("Difference to ground energy")

    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in labels if l != r"$E_1-E_0$"] + [labels.index(r"$E_1-E_0$")]
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="lower center", ncol=-(-len(labels) // 2), fontsize=7,
               handlelength=2.2, columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
