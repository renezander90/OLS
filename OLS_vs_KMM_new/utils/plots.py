import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# Legend entries multiply quickly in these multi-series plots, so they use a
# slightly smaller, fixed font size instead of the (large) global rcParams
# font size set by `run_param_rc`.
_LEGEND_FONTSIZE = 15

# Fixed method colors shared across all plots: GOLS is blue, KMM is green.
# Root-adapted GOLS (used only in `plot_gols_adapted_vs_kmm_comparison`) gets
# its own orange so it stays visually distinct from both.
_GOLS_COLOR = "#4C78A8"
_KMM_COLOR = "#2CA02C"
_ADAPTED_COLOR = "#F58518"

# Marker shapes cycled per shot count (color/linestyle already encode the
# method, so shot count is distinguished via marker shape + alpha instead).
_SHOT_MARKERS = ["o", "s", "^", "D", "v", "P", "*", "X"]


def _shots_label(shots):
    return f"{shots:,}"


def _shot_styles(shots_ls):
    """Map each shot count to a (marker, alpha) pair.

    Alpha increases with shot count (more shots -> more opaque/reliable),
    marker shape cycles through `_SHOT_MARKERS` so shot counts remain
    distinguishable even when colors are fixed per method.
    """
    n_shots = len(shots_ls)
    alphas = np.linspace(0.35, 1.0, n_shots) if n_shots > 1 else np.array([1.0])
    return {
        shots: (_SHOT_MARKERS[i % len(_SHOT_MARKERS)], alphas[i])
        for i, shots in enumerate(shots_ls)
    }


def plot_energy_vs_krylov_dimension(results, shots_ls, cutoff, E0, ylim=None, zoom_margin=None):
    """Line plot of GOLS vs KMM energies as a function of Krylov dimension K.

    One panel for estimated energies, one for true energies. GOLS is always
    blue (solid line) and KMM is always green (dashed line); shot counts are
    distinguished by marker shape and alpha (more shots -> more opaque), at a
    fixed `cutoff`.

    By default the y-axis autoscales to fit all curves. To zoom in on the
    region around the true ground-state energy `E0`, pass either:
      - `zoom_margin`: sets `ylim = (E0 - zoom_margin, E0 + zoom_margin)`.
      - `ylim`: an explicit `(ymin, ymax)` tuple, taking precedence over
        `zoom_margin`.
    """
    D = results["D"]
    Ks = np.arange(D + 1)

    if ylim is None and zoom_margin is not None:
        ylim = (E0 - zoom_margin, E0 + zoom_margin)

    n_shots = len(shots_ls)
    shot_styles = _shot_styles(shots_ls)

    fig, (ax_est, ax_true) = plt.subplots(1, 2, figsize=(20, 8), sharey=True)

    for shots in shots_ls:
        data = results[(shots, cutoff)]
        marker, alpha = shot_styles[shots]
        ax_est.plot(Ks, data["E_gols_ls_estimate"], color=_GOLS_COLOR, marker=marker, alpha=alpha)
        ax_est.plot(Ks, data["E_kmm_ls_estimate"], color=_KMM_COLOR, marker=marker, linestyle="--", alpha=alpha)
        ax_true.plot(Ks, data["E_gols_ls_true"], color=_GOLS_COLOR, marker=marker, alpha=alpha)
        ax_true.plot(Ks, data["E_kmm_ls_true"], color=_KMM_COLOR, marker=marker, linestyle="--", alpha=alpha)

    for ax, title in ((ax_est, "Estimated energy"), (ax_true, "True energy")):
        ax.axhline(E0, color="k", linestyle=":", linewidth=1.2)
        ax.set_xlabel("Krylov subspace dimension K")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ylim is not None:
            ax.set_ylim(*ylim)

    ax_est.set_ylabel("Energy")

    shot_handles = [
        Line2D([0], [0], color="gray", marker=shot_styles[shots][0], alpha=shot_styles[shots][1],
               linestyle="none", markersize=10, label=f"shots={_shots_label(shots)}")
        for shots in shots_ls
    ]
    method_handles = [
        Line2D([0], [0], color=_GOLS_COLOR, linestyle="-", label="GOLS"),
        Line2D([0], [0], color=_KMM_COLOR, linestyle="--", label="KMM"),
        Line2D([0], [0], color="k", linestyle=":", label="True ground-state energy"),
    ]
    fig.legend(handles=shot_handles + method_handles, loc="lower center",
               ncol=min(n_shots + len(method_handles), 5), bbox_to_anchor=(0.5, 0.02),
               fontsize=_LEGEND_FONTSIZE)

    fig.suptitle(f"GOLS vs KMM energy convergence (cutoff={cutoff:g})", y=0.97)
    fig.subplots_adjust(top=0.82, bottom=0.28, wspace=0.06)
    plt.show()


def plot_gols_vs_kmm_comparison(results, shots_ls, K, cutoff, E0, fixed_energies=None, ylim=None, zoom_margin=None):
    """Bar-chart comparison of GOLS vs KMM energies at a fixed Krylov dimension K.

    By default the y-axis autoscales to fit all bars. To zoom in on the region
    around the true ground-state energy `E0`, pass either:
      - `zoom_margin`: sets `ylim = (E0 - zoom_margin, E0 + zoom_margin)`.
      - `ylim`: an explicit `(ymin, ymax)` tuple, taking precedence over
        `zoom_margin`.
    """
    if ylim is None and zoom_margin is not None:
        ylim = (E0 - zoom_margin, E0 + zoom_margin)

    shots_labels = [_shots_label(shots) for shots in shots_ls]
    final_est = [results[(shots, cutoff)]["E_gols_ls_estimate"][K] for shots in shots_ls]
    final_true = [results[(shots, cutoff)]["E_gols_ls_true"][K] for shots in shots_ls]
    kmm_est = [results[(shots, cutoff)]["E_kmm_ls_estimate"][K] for shots in shots_ls]
    kmm_true = [results[(shots, cutoff)]["E_kmm_ls_true"][K] for shots in shots_ls]

    x = np.arange(len(shots_labels))
    width = 0.22

    fig, ax = plt.subplots(figsize=(14, 8))
    bar_kwargs = dict(edgecolor="black", linewidth=0.6)

    ax.bar(x - width, final_true, width, label="GOLS true", color=_GOLS_COLOR, alpha=0.9, **bar_kwargs)
    ax.bar(x, final_est, width, label="GOLS estimate", color=_GOLS_COLOR, alpha=0.35, hatch="//", **bar_kwargs)
    ax.bar(x + width, kmm_true, width, label="KMM true", color=_KMM_COLOR, alpha=0.9, **bar_kwargs)
    ax.bar(x + 2 * width, kmm_est, width, label="KMM estimate", color=_KMM_COLOR, alpha=0.35, hatch=".", **bar_kwargs)

    ax.axhline(E0, color="k", linestyle="--", linewidth=1.2, label="True ground-state energy")
    if fixed_energies:
        for name, value in fixed_energies.items():
            ax.axhline(value, linestyle=":", linewidth=1.2, label=name)

    ax.set_xticks(x)
    ax.set_xticklabels(shots_labels)
    ax.set_ylabel("Energy")
    ax.set_xlabel("Shots")
    ax.set_title(f"GOLS vs KMM comparison for Krylov dimension {K} and cutoff {cutoff:g}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=_LEGEND_FONTSIZE)
    ax.grid(alpha=0.3)
    if ylim is not None:
        ax.set_ylim(*ylim)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()


def plot_gols_adapted_vs_kmm_comparison(data, E0, ylim=None, zoom_margin=None):
    """Bar-chart comparison of standard GOLS, root-adapted GOLS, and KMM at fixed K.

    `data` is the dict returned by `evaluate_gols_adapted_vs_kmm`.

    By default the y-axis autoscales to fit all bars. To zoom in on the region
    around the true ground-state energy `E0`, pass either:
      - `zoom_margin`: sets `ylim = (E0 - zoom_margin, E0 + zoom_margin)`.
      - `ylim`: an explicit `(ymin, ymax)` tuple, taking precedence over
        `zoom_margin`.
    """
    if ylim is None and zoom_margin is not None:
        ylim = (E0 - zoom_margin, E0 + zoom_margin)

    shots_ls = data["shots_ls"]
    K = data["K"]
    cutoff = data["cutoff"]
    shots_labels = [_shots_label(shots) for shots in shots_ls]

    x = np.arange(len(shots_labels))
    width = 0.13

    fig, ax = plt.subplots(figsize=(16, 9))

    ax.bar(x - 2.5 * width, data["gols_true"], width, label="Standard OLS true",
           color=_GOLS_COLOR, alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(x - 1.5 * width, data["gols_est"], width, label="Standard OLS estimate",
           color=_GOLS_COLOR, alpha=0.35, edgecolor="black", linewidth=0.5, hatch="//")

    ax.bar(x - 0.5 * width, data["adapted_true"], width, label="Adapted OLS true",
           color=_ADAPTED_COLOR, alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(x + 0.5 * width, data["adapted_est"], width, label="Adapted OLS estimate",
           color=_ADAPTED_COLOR, alpha=0.35, edgecolor="black", linewidth=0.5, hatch="\\\\")

    ax.bar(x + 1.5 * width, data["kmm_true"], width, label="KMM true",
           color=_KMM_COLOR, alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(x + 2.5 * width, data["kmm_est"], width, label="KMM estimate",
           color=_KMM_COLOR, alpha=0.35, edgecolor="black", linewidth=0.5, hatch=".")

    ax.axhline(E0, color="k", linestyle="--", linewidth=1.2, label="True ground-state energy")

    ax.set_xticks(x)
    ax.set_xticklabels(shots_labels)
    ax.set_ylabel("Energy")
    ax.set_xlabel("Shots")
    ax.set_title(f"Standard vs adapted OLS and KMM (K={K}, cutoff={cutoff:g})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=_LEGEND_FONTSIZE)
    ax.grid(alpha=0.3)
    if ylim is not None:
        ax.set_ylim(*ylim)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    plt.show()


def plot_root_adaptation(data, E0=None, xlim=None):
    """Strip plot of GOLS filter-polynomial roots before vs after adaptation.

    `data` is the dict returned by `evaluate_gols_adapted_vs_kmm`, which
    includes `tau_ls` (original tau values, up to K) and `adapted_tau_ls`
    (after root adaptation), one array per shot count. Polynomial roots are
    `1 / tau` and are shown on the x-axis.

    The y-axis has one row per shot count; within each row, the original
    GOLS roots (blue, drawn slightly above) and the root-adapted GOLS roots
    (orange, drawn slightly below) are connected by a thin line with dot
    markers, so root positions can be compared directly on a shared x-axis.

    If `E0` (the true ground-state energy) is given, a vertical dotted line
    is drawn at `-E0` for reference.

    Pass `xlim=(xmin, xmax)` to zoom in on a particular region of root
    values; by default the x-axis autoscales.
    """
    shots_ls = data["shots_ls"]
    K = data["K"]
    cutoff = data["cutoff"]
    n_shots = len(shots_ls)

    fig, ax = plt.subplots(figsize=(14, 0.9 * n_shots + 3))

    y_offset = 0.15
    for i, (shots, tau, tau_adapted) in enumerate(zip(shots_ls, data["tau_ls"], data["adapted_tau_ls"])):
        roots = np.sort(1.0 / np.asarray(tau, dtype=float))
        roots_adapted = np.sort(1.0 / np.asarray(tau_adapted, dtype=float))
        ax.plot(roots, np.full_like(roots, i + y_offset), color=_GOLS_COLOR, marker="o", alpha=0.8)
        ax.plot(roots_adapted, np.full_like(roots_adapted, i - y_offset), color=_ADAPTED_COLOR,
                marker="o", linestyle="--", alpha=0.8)

    if E0 is not None:
        ax.axvline(-E0, color="k", linestyle=":", linewidth=1.2)

    ax.set_yticks(np.arange(n_shots))
    ax.set_yticklabels([f"shots={_shots_label(shots)}" for shots in shots_ls])
    ax.set_ylim(-0.6, n_shots - 0.4)
    ax.set_xlabel(r"Root value ($1 / \tau$)")
    ax.set_title(f"GOLS vs root-adapted GOLS polynomial roots (K={K}, cutoff={cutoff:g})")
    ax.grid(alpha=0.3, axis="x")
    if xlim is not None:
        ax.set_xlim(*xlim)

    method_handles = [
        Line2D([0], [0], color=_GOLS_COLOR, marker="o", linestyle="-", label="GOLS"),
        Line2D([0], [0], color=_ADAPTED_COLOR, marker="o", linestyle="--", label="Root-adapted GOLS"),
    ]
    if E0 is not None:
        method_handles.append(Line2D([0], [0], color="k", linestyle=":", label=r"$-E_0$"))
    ax.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=len(method_handles), fontsize=_LEGEND_FONTSIZE)

    fig.subplots_adjust(bottom=0.3)
    plt.show()
