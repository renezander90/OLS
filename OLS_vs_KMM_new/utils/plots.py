import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import ast
import json
from pathlib import Path

# Legend entries multiply quickly in these multi-series plots, so they use a
# slightly smaller, fixed font size instead of the (large) global rcParams
# font size set by `run_param_rc`.
_LEGEND_FONTSIZE = 15

# Fixed method colors shared across all plots: GOLS is blue, KMM is green.
# Root-adapted GOLS and Safeguarded GOLS get distinct warm colors.
_GOLS_COLOR = "#4C78A8"
_KMM_COLOR = "#2CA02C"
_ADAPTED_COLOR = "#F58518"
_SAFEGUARD_COLOR = "#EB6834"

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

    for ax, title in ((ax_est, "Energy estimation"), (ax_true, "True energy")):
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

def load_histogram_results(cache_path="tk_cache/histogram_results_safeguard.json"):
    """Load precomputed histogram results dictionary from a JSON file.

    Handles both key formats: ``(shots, rep, k)`` and ``(shots, cutoff, rep, k)``.
    """
    path = Path(cache_path)
    if not path.exists():
        fallbacks = [
            path.parent / "histogram_results_safeguard.json",
            path.parent / "histogram_results_cutoff_aligned.json",
            path.parent / "histogram_results_cutoff.json",
            path.parent / "histogram_results.json",
        ]
        for fb in fallbacks:
            if fb.exists():
                path = fb
                break
        else:
            raise FileNotFoundError(f"Histogram cache not found at {path} or fallbacks")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    result = {}
    for key, dct in raw.items():
        parsed_dict = {}
        for k_str, v in dct.items():
            if isinstance(k_str, str):
                if (k_str.startswith("[") and k_str.endswith("]")) or (k_str.startswith("(") and k_str.endswith(")")):
                    parts = [p.strip() for p in k_str[1:-1].split(",")]
                    if len(parts) == 4:
                        parsed_k = (int(parts[0]), float(parts[1]), int(parts[2]), int(parts[3]))
                    elif len(parts) == 3:
                        parsed_k = (int(parts[0]), int(parts[1]), int(parts[2]))
                    else:
                        parsed_k = tuple(ast.literal_eval(k_str))
                else:
                    parsed_k = tuple(ast.literal_eval(k_str))
            elif isinstance(k_str, list):
                parsed_k = tuple(k_str)
            else:
                parsed_k = k_str
            parsed_dict[parsed_k] = float(v)
        result[key] = parsed_dict
    return result


def _extract_histogram_series(data, shots, k=2, cutoff=1e-2, key="E_gols_ls_estimate_histogram", max_reps=None):
    if key not in data or not data[key]:
        return np.array([], dtype=float)
    dct = data[key]
    sample_key = next(iter(dct.keys()))
    if len(sample_key) == 3:  # (shots, rep, k)
        vals = [
            v for k_tuple, v in dct.items()
            if k_tuple[0] == shots and k_tuple[2] == k and (max_reps is None or k_tuple[1] < max_reps)
        ]
    elif len(sample_key) == 4:  # (shots, cutoff, rep, k)
        vals = [
            v
            for k_tuple, v in dct.items()
            if k_tuple[0] == shots
            and (cutoff is None or abs(k_tuple[1] - cutoff) < 1e-6)
            and k_tuple[3] == k
            and (max_reps is None or k_tuple[2] < max_reps)
        ]
    else:
        raise ValueError(f"Unknown key structure in histogram data: {sample_key}")
    arr = np.array(vals, dtype=float)
    return arr[~np.isnan(arr)]

def plot_gols_vs_kmm_histogram(
    data_or_path="tk_cache/histogram_results_safeguard.json",
    k=2,
    cutoff=1e-2,
    shots_ls=(1000, 10000, 100000),
    E0=None,
    bins=15,
    mode="both",
    include_safeguard="auto",
    include_adapted=None,
    normalize=False,
    max_reps=None,
    xlim=None,
    ylim_y=None,
    zoom_margin=None,
    save_path="figs/gols_vs_kmm_histogram.pdf",
    group_by="shots",
    fontsize=20,
    title_fontsize=None,
    label_fontsize=None,
    tick_fontsize=None,
    legend_fontsize=None,
    show=True,
    rwidth=None,
    kmm_label="KMM",
    legend="each",
    title_style="full",
    include_gols=True,
):
    """Plot histograms of GOLS vs KMM energy measurements across repeated runs at order(s) k.

    Parameters
    ----------
    data_or_path : dict or str or Path, default="tk_cache/histogram_results_safeguard.json"
        Histogram results dictionary or path to a JSON file.
    k : int or sequence of int, default=2
        Krylov subspace dimension(s) / polynomial degree(s). If multiple values
        are passed, histograms for each k are plotted side by side.
    cutoff : float, default=1e-2
        Whitening cutoff used during evaluation.
    shots_ls : int or sequence of int, default=(1000, 10000, 100000)
        Shot counts to display.
    E0 : float, optional
        True ground-state energy for drawing a reference line.
    bins : int or sequence, default=15
        Number of histogram bins or explicit bin edges.
    mode : {"both", "estimate", "true"}, default="both"
        Whether to plot estimated energies, true energies, or both (2 rows).
    include_safeguard : bool or {"auto"}, default="auto"
        Whether to include safeguarded GOLS in the histogram. If "auto", it is
        automatically included whenever safeguard data is present in `data`.
    include_adapted : bool or None, default=None
        Backwards-compatible alias for include_safeguard, or to include RAGOLS if True.
    normalize : bool or {"probability", "relative", "peak", "density"}, default=False
        Whether to normalize the histogram y-axis.
        - False: Raw frequency count.
        - True / "probability" / "relative": Relative frequencies (fraction of runs per bin,
          sum of heights = 1), with y-axis spanning [0, 1] by default.
        - "peak": Heights scaled so the maximum bin count is 1.0, with y-axis spanning [0, 1].
        - "density": Probability density (integral = 1).
    xlim : tuple of (float, float), optional
        Explicit x-axis limits.
    ylim_y : tuple of (float, float), optional
        Explicit y-axis limits (e.g. (0, 1)). Defaults to (0, 1) when normalize is True or "peak".
    zoom_margin : float, optional
        Zoom x-axis to ``[E0 - zoom_margin, E0 + zoom_margin]``.
    save_path : str or Path or None, default="figs/gols_vs_kmm_histogram.pdf"
        Path where the figure will be saved. Set to None to disable saving.
    group_by : {"shots", "k"}, default="shots"
        Column ordering when multiple shot counts and k values are provided.
        "shots" groups by shot count with k side by side; "k" groups by k.
    fontsize : int or float, default=20
        Base font size used to scale plot text elements.
    title_fontsize : int or float, optional
        Font size for subplot titles. Defaults to ``fontsize + 2``.
    label_fontsize : int or float, optional
        Font size for axis labels. Defaults to ``fontsize``.
    tick_fontsize : int or float, optional
        Font size for axis tick labels. Defaults to ``fontsize - 4``.
    legend_fontsize : int or float, optional
        Font size for legend entries. Defaults to ``fontsize - 4``.
    rwidth : float or None, default=None
        Relative width of the bars as a fraction of the bin width (e.g. 0.85 to leave visual gaps between bins).
    kmm_label : str, default="KMM"
        Legend label of the KMM series (e.g. "Krylov").
    legend : {"each", "first", "figure"}, default="each"
        "each": a legend in every panel; "first": only in the first panel;
        "figure": a single shared legend below the panels.
    title_style : {"full", "compact"}, default="full"
        "full": every panel title has the method, K, M and cutoff.
        "compact": one figure title with the method ("State preparation"/"Energy estimation"),
        M and the cutoff; panel titles show only K (plus M if several shot counts are plotted,
        and the method if mode="both").
    include_gols : bool, default=True
        Whether to include the (plain) GOLS histogram.
    """
    if title_style not in ("full", "compact"):
        raise ValueError(f"title_style must be 'full' or 'compact', got {title_style!r}")
    if legend not in ("each", "first", "figure"):
        raise ValueError(f"legend must be 'each', 'first' or 'figure', got {legend!r}")
    if isinstance(data_or_path, (str, Path)):
        data = load_histogram_results(data_or_path)
    else:
        data = data_or_path

    if include_adapted is not None and include_safeguard == "auto":
        include_safeguard = include_adapted

    if title_fontsize is None:
        title_fontsize = int(fontsize + 2)
    if label_fontsize is None:
        label_fontsize = int(fontsize)
    if tick_fontsize is None:
        tick_fontsize = max(int(fontsize - 4), 10)
    if legend_fontsize is None:
        legend_fontsize = max(int(fontsize - 4), 10)

    if isinstance(k, (int, np.integer)):
        k_ls = [int(k)]
    else:
        k_ls = [int(val) for val in k]

    if isinstance(shots_ls, (int, np.integer)):
        shots_ls = [int(shots_ls)]
    else:
        shots_ls = [int(s) for s in shots_ls]

    if xlim is None and zoom_margin is not None and E0 is not None:
        xlim = (E0 - zoom_margin, E0 + zoom_margin)

    if group_by == "k":
        col_pairs = [(shots, k_val) for k_val in k_ls for shots in shots_ls]
    else:
        col_pairs = [(shots, k_val) for shots in shots_ls for k_val in k_ls]

    n_cols = len(col_pairs)

    if mode == "both":
        fig, axes = plt.subplots(2, n_cols, figsize=(6 * n_cols, 10), sharey="row")
        modes = ["estimate", "true"]
    else:
        fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5.5), sharey=True)
        modes = [mode]

    axes = np.array(axes).reshape(len(modes), n_cols)

    for row_idx, current_mode in enumerate(modes):
        gols_key = f"E_gols_ls_{current_mode}_histogram"
        kmm_key = f"E_kmm_ls_{current_mode}_histogram"
        safeguard_key = f"E_gols_safeguard_ls_{current_mode}_histogram"
        if safeguard_key not in data and f"E_gols_safeguarded_ls_{current_mode}_histogram" in data:
            safeguard_key = f"E_gols_safeguarded_ls_{current_mode}_histogram"
        adapted_key = f"E_gols_adapted_ls_{current_mode}_histogram"
        title_prefix = "Energy estimation" if current_mode == "estimate" else "State preparation"

        for col_idx, (shots, k_val) in enumerate(col_pairs):
            ax = axes[row_idx, col_idx]
            gols_vals = _extract_histogram_series(data, shots, k=k_val, cutoff=cutoff, key=gols_key, max_reps=max_reps)
            kmm_vals = _extract_histogram_series(data, shots, k=k_val, cutoff=cutoff, key=kmm_key, max_reps=max_reps)
            safeguard_vals = (
                _extract_histogram_series(data, shots, k=k_val, cutoff=cutoff, key=safeguard_key, max_reps=max_reps)
                if include_safeguard in (True, "auto")
                else np.array([], dtype=float)
            )
            adapted_vals = (
                _extract_histogram_series(data, shots, k=k_val, cutoff=cutoff, key=adapted_key, max_reps=max_reps)
                if include_adapted is True
                else np.array([], dtype=float)
            )

            series_to_plot = []
            if include_gols:
                series_to_plot.append(("GOLS", gols_vals, _GOLS_COLOR))
            series_to_plot.append((kmm_label, kmm_vals, _KMM_COLOR))
            if len(safeguard_vals) > 0:
                series_to_plot.append(("sGOLS", safeguard_vals, _SAFEGUARD_COLOR))
            if len(adapted_vals) > 0:
                series_to_plot.append(("RAGOLS", adapted_vals, _ADAPTED_COLOR))

            nonempty = [vals for _, vals, _ in series_to_plot if len(vals) > 0]
            all_vals = np.concatenate(nonempty) if nonempty else np.array([], dtype=float)
            if len(all_vals) == 0:
                cutoff_no_data = rf"\n$\bar{{\lambda}} = {cutoff:g}$" if cutoff is not None else ""
                ax.text(0.5, 0.5, rf"No data\n$K = {k_val}$, $M = {_shots_label(shots)}${cutoff_no_data}",
                        ha="center", va="center", transform=ax.transAxes, fontsize=label_fontsize)
                continue

            bin_range = (xlim[0], xlim[1]) if xlim is not None else None
            bin_edges = np.histogram_bin_edges(all_vals, bins=bins, range=bin_range)
            alpha = 0.5 if len(series_to_plot) > 2 else 0.65

            for label, vals, color in series_to_plot:
                if len(vals) > 0:
                    weights = None
                    density = False
                    if normalize in (True, "probability", "relative"):
                        weights = np.ones_like(vals, dtype=float) / len(vals)
                    elif normalize == "peak":
                        counts, _ = np.histogram(vals, bins=bin_edges)
                        max_c = np.max(counts) if len(counts) > 0 and np.max(counts) > 0 else 1.0
                        weights = np.ones_like(vals, dtype=float) / max_c
                    elif normalize == "density":
                        density = True

                    ax.hist(
                        vals,
                        bins=bin_edges,
                        weights=weights,
                        density=density,
                        color=color,
                        alpha=alpha,
                        label=label,
                        edgecolor="black",
                        linewidth=0.5,
                        rwidth=rwidth,
                    )

            if E0 is not None:
                ax.axvline(E0, color="k", linestyle="--", linewidth=1.5, label=r"True $\lambda_0$")
                

            cutoff_str = rf", $\bar{{\lambda}} = {cutoff:g}$" if cutoff is not None else ""
            col_label = rf"$K = {k_val}$, $M = {_shots_label(shots)}${cutoff_str}"

            if title_style == "compact":
                sub = rf"$K = {k_val}$"
                if len(shots_ls) > 1:
                    sub += rf", $M = {_shots_label(shots)}$"
                if len(modes) > 1:
                    sub = f"{title_prefix}: {sub}"
                ax.set_title(sub, fontsize=title_fontsize)
            else:
                ax.set_title(f"{title_prefix} ({col_label})", fontsize=title_fontsize)
            ax.set_xlabel("Energy", fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            ax.grid(alpha=0.3)
            if col_idx == 0:
                if normalize in (True, "probability", "relative"):
                    ylabel = "Probability"
                elif normalize == "peak":
                    ylabel = "Normalized frequency (peak=1)"
                elif normalize == "density":
                    ylabel = "Density"
                else:
                    ylabel = "Occurrences"
                ax.set_ylabel(ylabel, fontsize=label_fontsize)

            if xlim is not None:
                ax.set_xlim(*xlim)

            if ylim_y is not None:
                ax.set_ylim(*ylim_y)
            elif normalize in (True, "probability", "relative", "peak"):
                ax.set_ylim(0, 1)

            if legend == "each":
                ax.legend(fontsize=legend_fontsize)

        if title_style == "compact" and row_idx == len(modes) - 1:
            parts = []
            if len(shots_ls) == 1:
                parts.append(rf"$M = {_shots_label(shots_ls[0])}$")
            if cutoff is not None:
                parts.append(rf"$\bar{{\lambda}} = {cutoff:g}$")
            details = ", ".join(parts)
            head = title_prefix if len(modes) == 1 else ""
            sup = f"{head} ({details})" if head and details else (head or details)
            if sup:
                fig.suptitle(sup, fontsize=title_fontsize + 3)

        if legend != "each" and row_idx == len(modes) - 1:
            # one legend: collect unique entries over all panels (a series may be missing in some panels)
            entries = {}
            for a in axes.ravel():
                for h, lab in zip(*a.get_legend_handles_labels()):
                    entries.setdefault(lab, h)
            if entries:
                if legend == "first":
                    axes[0, 0].legend(list(entries.values()), list(entries.keys()), fontsize=legend_fontsize)
                else:
                    fig.legend(list(entries.values()), list(entries.keys()), loc="upper center",
                               bbox_to_anchor=(0.5, 0.0), ncol=len(entries), fontsize=legend_fontsize,
                               frameon=True)

        fig.tight_layout(rect=(0, 0, 1, 0.96))
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
        if show:
            plt.show()
    return fig, axes


def plot_gols_vs_kmm_errorbars(
    data_or_path="tk_cache/histogram_results_safeguard.json",
    shots=1000,
    cutoff=0.1,
    k_ls=None,
    E0=None,
    mode="true",
    error_type="std",
    include_safeguard="auto",
    include_adapted=None,
    include_gols=True,
    include_kmm=True,
    include_exact=None,
    exact_gols=None,
    exact_color=None,
    exact_label="Exact GOLS",
    max_reps=None,
    jitter=0.08,
    capsize=4,
    markersize=7,
    linewidth=1.8,
    ylim=None,
    zoom_margin=None,
    save_path=None,
    title=None,
    xlabel=r"Polynomial order $k$",
    fontsize=16,
    title_fontsize=None,
    label_fontsize=None,
    tick_fontsize=None,
    legend_fontsize=None,
    show=True,
):
    """Plot energy measurements across repeated runs with error bars as a function of iteration k.

    For a given shot count and cutoff, this plots the mean (or median) energy across
    histogram repetitions for each iteration / polynomial degree k, with error
    bars indicating statistical dispersion across repeated runs.

    Parameters
    ----------
    data_or_path : dict or str or Path, default="tk_cache/histogram_results_safeguard.json"
        Histogram results dictionary or path to a JSON file.
    shots : int, default=1000
        Number of shots for the quantum measurement.
    cutoff : float, default=0.1
        Whitening cutoff used during evaluation.
    k_ls : sequence of int, optional
        Krylov dimensions / degrees to include. If None, auto-detected from data.
    E0 : float, optional
        True ground-state energy for drawing a horizontal reference line.
    mode : {"true", "both", "estimate", "overlay"}, default="true"
        - "true": Single subplot of True energy vs k.
        - "both": Two side-by-side subplots (Estimated energy on left, True energy on right).
        - "estimate": Single subplot of Estimated energy vs k.
        - "overlay": Single subplot showing both Estimated (dashed) and True (solid).
    error_type : {"std", "sem", "ci95", "percentile"}, default="std"
        - "std": Sample standard deviation across repetitions (shows shot fluctuation).
        - "sem": Standard error of the mean (std / sqrt(N)).
        - "ci95": 95% confidence interval of the mean (1.96 * sem).
        - "percentile": Median with 25 and 75 percentiles.
    include_safeguard : bool or {"auto"}, default="auto"
        Whether to include safeguarded GOLS. If "auto", included if safeguard data is present.
    include_adapted : bool or None, default=None
        Backwards-compatible alias for include_safeguard, or to include RAGOLS if True.
    include_gols : bool, default=True
        Whether to include GOLS.
    include_kmm : bool, default=True
        Whether to include KMM.
    max_reps : int, optional
        Maximum number of repetitions to include.
    jitter : float, default=0.08
        Horizontal offset applied between methods to prevent error bars from overlapping.
    capsize : float, default=4
        Length of error bar caps in points.
    markersize : float, default=7
        Size of markers.
    linewidth : float, default=1.8
        Width of connecting lines.
    ylim : tuple of (float, float), optional
        Explicit y-axis limits.
    zoom_margin : float, optional
        Zoom y-axis to [E0 - zoom_margin, E0 + zoom_margin].
    save_path : str or Path or None, optional
        Path where the figure will be saved.
    title : str, optional
        Custom plot title. If None, defaults to shots and cutoff only.
    xlabel : str, default=r"Iterations $k$"
        X-axis label.
    fontsize : int or float, default=16
        Base font size.
    title_fontsize : int or float, optional
        Font size for subplot titles.
    label_fontsize : int or float, optional
        Font size for axis labels.
    tick_fontsize : int or float, optional
        Font size for tick labels.
    legend_fontsize : int or float, optional
        Font size for legend entries.
    show : bool, default=True
        Whether to call plt.show().

    Returns
    -------
    fig, axes : tuple
        Matplotlib figure and axes object(s).
    """
    if isinstance(data_or_path, (str, Path)):
        data = load_histogram_results(data_or_path)
    else:
        data = data_or_path

    if include_adapted is not None and include_safeguard == "auto":
        include_safeguard = include_adapted

    if title_fontsize is None:
        title_fontsize = int(fontsize + 2)
    if label_fontsize is None:
        label_fontsize = int(fontsize)
    if tick_fontsize is None:
        tick_fontsize = max(int(fontsize - 4), 10)
    if legend_fontsize is None:
        legend_fontsize = max(int(fontsize - 4), 10)

    # Determine methods to plot
    methods = []
    if include_gols:
        methods.append(("GOLS", "E_gols_ls_{m}_histogram", _GOLS_COLOR, "s"))
    if include_kmm:
        methods.append(("KMM", "E_kmm_ls_{m}_histogram", _KMM_COLOR, "o"))

    if include_safeguard in (True, "auto"):
        for safe_prefix in ("E_gols_safeguard_ls_{m}_histogram", "E_gols_safeguarded_ls_{m}_histogram"):
            sample_key = safe_prefix.format(m="estimate")
            if sample_key in data and len(data[sample_key]) > 0:
                methods.append(("sGOLS", safe_prefix, _SAFEGUARD_COLOR, "^"))
                break

    if include_adapted is True:
        adapted_key = "E_gols_adapted_ls_estimate_histogram"
        if adapted_key in data and len(data[adapted_key]) > 0:
            methods.append(("RAGOLS", "E_gols_adapted_ls_{m}_histogram", _ADAPTED_COLOR, "v"))

    # Auto-detect k_ls if not provided
    if k_ls is None:
        detected_ks = set()
        for _, key_tmpl, _, _ in methods:
            for m_sub in ("true", "estimate"):
                sample_key = key_tmpl.format(m=m_sub)
                if sample_key in data:
                    for k_tuple in data[sample_key].keys():
                        if len(k_tuple) == 4 and k_tuple[0] == shots and (cutoff is None or abs(k_tuple[1] - cutoff) < 1e-6):
                            detected_ks.add(k_tuple[3])
                        elif len(k_tuple) == 3 and k_tuple[0] == shots:
                            detected_ks.add(k_tuple[2])
        k_ls = sorted(detected_ks) if detected_ks else [1, 2, 3, 4, 5, 6, 7, 8]
    k_ls = np.array(k_ls, dtype=int)

    # Compute horizontal jitter for each method
    n_methods = len(methods)
    if n_methods > 1 and jitter > 0:
        offsets = np.linspace(-jitter * (n_methods - 1) / 2, jitter * (n_methods - 1) / 2, n_methods)
    else:
        offsets = np.zeros(n_methods)

    # Process exact GOLS trajectory if requested
    if exact_gols is None and include_exact is not None:
        exact_gols = include_exact

    exact_vals = None
    if exact_gols is not None and exact_gols is not False:
        if isinstance(exact_gols, (list, np.ndarray, tuple)):
            exact_vals = np.asarray(exact_gols, dtype=float)
        elif isinstance(exact_gols, dict):
            c_key = f"{cutoff:g}" if cutoff is not None else "0.001"
            if c_key in exact_gols:
                sub = exact_gols[c_key]
                sub_vals = sub["E_exact"] if isinstance(sub, dict) and "E_exact" in sub else sub
                exact_vals = np.array([sub_vals[k - 1] for k in k_ls if k - 1 < len(sub_vals)], dtype=float)
            elif cutoff in exact_gols:
                sub_vals = exact_gols[cutoff]
                sub_vals = sub_vals["E_exact"] if isinstance(sub_vals, dict) and "E_exact" in sub_vals else sub_vals
                exact_vals = np.array([sub_vals[k - 1] for k in k_ls if k - 1 < len(sub_vals)], dtype=float)
            else:
                exact_vals = np.array([exact_gols.get(k, np.nan) for k in k_ls], dtype=float)
        elif exact_gols is True:
            cache_candidates = [
                Path("tk_cache/exact_gols_hadamard.json"),
                Path("OLS_vs_KMM_new/tk_cache/exact_gols_hadamard.json"),
            ]
            if isinstance(data_or_path, (str, Path)):
                cache_candidates.insert(0, Path(data_or_path).parent / "exact_gols_hadamard.json")
            for c_path in cache_candidates:
                if c_path.exists():
                    try:
                        with open(c_path, "r", encoding="utf-8") as f:
                            edata = json.load(f)
                        c_key = f"{cutoff:g}" if cutoff is not None else "0.001"
                        if c_key in edata:
                            sub_vals = edata[c_key]["E_exact"]
                            exact_vals = np.array([sub_vals[k - 1] for k in k_ls if k - 1 < len(sub_vals)], dtype=float)
                            break
                    except Exception:
                        pass

    # Determine default title (shots and cutoff only)
    cutoff_str = f"{cutoff:g}" if cutoff is not None else "None"
    if title is None:
        if cutoff is not None:
            title = rf"Shots $M = {_shots_label(shots)}$, Cutoff $\bar{{\lambda}} = {cutoff_str}$"
        else:
            title = rf"Shots $M = {_shots_label(shots)}$"

    # Determine error label
    if error_type == "std":
        err_label = r"$\pm 1\sigma$ (Std Dev across runs)"
    elif error_type == "sem":
        err_label = r"$\pm 1$ SEM ($\sigma / \sqrt{N}$)"
    elif error_type == "ci95":
        err_label = "95% CI of mean"
    elif error_type == "percentile":
        err_label = "Median [25%, 75%]"
    else:
        err_label = error_type

    # Setup layout
    if mode == "both":
        fig, (ax_est, ax_true) = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
        panels = [("estimate", ax_est, "Energy estimation"), ("true", ax_true, "State preparation")]
    elif mode == "estimate":
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        panels = [("estimate", ax, title)]
    elif mode == "true":
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        panels = [("true", ax, title)]
    elif mode == "overlay":
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        panels = [("overlay", ax, title)]
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from 'both', 'estimate', 'true', 'overlay'.")

    # Plotting loop
    for current_mode, ax_p, panel_title in panels:
        if current_mode == "overlay":
            for m_idx, (m_name, key_tmpl, color, marker) in enumerate(methods):
                x_base = k_ls + offsets[m_idx]
                for sub_mode, ls, fill, label_suffix in [
                    ("true", "-", True, "true"),
                    ("estimate", "--", False, "estimate")
                ]:
                    key = key_tmpl.format(m=sub_mode)
                    centers, errs = [], []
                    for k_val in k_ls:
                        vals = _extract_histogram_series(data, shots, k=k_val, cutoff=cutoff, key=key, max_reps=max_reps)
                        if len(vals) == 0:
                            centers.append(np.nan)
                            errs.append(np.nan if error_type != "percentile" else [np.nan, np.nan])
                            continue
                        if error_type == "percentile":
                            med = np.median(vals)
                            centers.append(med)
                            errs.append([med - np.percentile(vals, 25), np.percentile(vals, 75) - med])
                        else:
                            mu = np.mean(vals)
                            s = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                            centers.append(mu)
                            if error_type == "std":
                                errs.append(s)
                            elif error_type == "sem":
                                errs.append(s / np.sqrt(len(vals)))
                            elif error_type == "ci95":
                                errs.append(1.96 * s / np.sqrt(len(vals)))

                    centers = np.array(centers)
                    if error_type == "percentile":
                        yerr = np.array(errs).T
                    else:
                        yerr = np.array(errs)

                    mfc = color if fill else "white"
                    ax_p.errorbar(
                        x_base, centers, yerr=yerr,
                        fmt=marker, linestyle=ls, color=color,
                        markerfacecolor=mfc, markeredgecolor=color, markeredgewidth=1.5,
                        capsize=capsize, markersize=markersize, linewidth=linewidth,
                        label=f"{m_name} ({label_suffix})"
                    )
        else:
            for m_idx, (m_name, key_tmpl, color, marker) in enumerate(methods):
                x_base = k_ls + offsets[m_idx]
                key = key_tmpl.format(m=current_mode)
                centers, errs = [], []
                for k_val in k_ls:
                    vals = _extract_histogram_series(data, shots, k=k_val, cutoff=cutoff, key=key, max_reps=max_reps)
                    if len(vals) == 0:
                        centers.append(np.nan)
                        errs.append(np.nan if error_type != "percentile" else [np.nan, np.nan])
                        continue
                    if error_type == "percentile":
                        med = np.median(vals)
                        centers.append(med)
                        errs.append([med - np.percentile(vals, 25), np.percentile(vals, 75) - med])
                    else:
                        mu = np.mean(vals)
                        s = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                        centers.append(mu)
                        if error_type == "std":
                            errs.append(s)
                        elif error_type == "sem":
                            errs.append(s / np.sqrt(len(vals)))
                        elif error_type == "ci95":
                            errs.append(1.96 * s / np.sqrt(len(vals)))

                centers = np.array(centers)
                if error_type == "percentile":
                    yerr = np.array(errs).T
                else:
                    yerr = np.array(errs)

                ax_p.errorbar(
                    x_base, centers, yerr=yerr,
                    fmt=marker, linestyle="-", color=color,
                    markerfacecolor=color, markeredgecolor="black", markeredgewidth=0.8,
                    capsize=capsize, markersize=markersize, linewidth=linewidth,
                    label=f"{m_name}"
                )

        if E0 is not None:
            ax_p.axhline(E0, color="k", linestyle=":", linewidth=1.5, label=r"True $\lambda_0$")

        if exact_vals is not None and len(exact_vals) > 0:
            c_exact = exact_color if exact_color is not None else "#1D3557"
            x_exact = k_ls[:len(exact_vals)]
            y_exact = exact_vals[:len(k_ls)]
            ax_p.plot(
                x_exact, y_exact,
                linestyle="--",
                color=c_exact,
                marker="s",
                markersize=max(markersize - 1, 4),
                markerfacecolor="white",
                markeredgecolor=c_exact,
                markeredgewidth=1.5,
                linewidth=linewidth + 0.2,
                label=exact_label,
                zorder=4,
            )

        if panel_title is not None:
            ax_p.set_title(panel_title, fontsize=title_fontsize)
        ax_p.set_xlabel(xlabel, fontsize=label_fontsize)
        ax_p.set_xticks(k_ls)
        ax_p.set_xticklabels([str(k) for k in k_ls])
        ax_p.tick_params(axis="both", labelsize=tick_fontsize)
        ax_p.grid(True, linestyle="--", alpha=0.4)
        ax_p.legend(fontsize=legend_fontsize, loc="best")

        if ylim is None and zoom_margin is not None and E0 is not None:
            ax_p.set_ylim(E0 - zoom_margin, E0 + zoom_margin)
        elif ylim is not None:
            ax_p.set_ylim(*ylim)

    first_ax = ax_est if mode == "both" else ax
    first_ax.set_ylabel("Energy", fontsize=label_fontsize)

    if mode == "both":
        fig.suptitle(title, fontsize=title_fontsize + 1, y=0.98)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, (ax_est, ax_true) if mode == "both" else ax
