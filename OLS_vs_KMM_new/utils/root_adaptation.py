import numpy as np

from .krylov import build_H_mats_up_to_r, load_or_compute_tk
from .Lanczos_polynomial_tools import compute_true_energy_from_roots
from .ols import OLS_energy_after_tau_from_moments, OLS_tau_from_moments, tau_to_coef, update_cheb_coeffs_linear
from .whitening import moments_from_Hr


def adapt_roots_step(tau, Tk_expvals, alpha, psi0, H_scaled, k, cutoff=1e-2):
    tau = np.asarray(tau, dtype=float).ravel()
    if tau.size == 0:
        raise ValueError("Adaptation needs at least one tau value.")

    tau_removed = np.delete(tau, k)
    coef_removed = tau_to_coef(tau_removed)
    D = coef_removed.size

    Hs = build_H_mats_up_to_r(Tk_expvals, D, r_max=3)
    m1, m2, m3 = moments_from_Hr(coef_removed, Hs[0], Hs[1], Hs[2], Hs[3], whiten=True, cutoff=cutoff)

    tau_opt = OLS_tau_from_moments(m1, m2, m3)
    tau_new = np.append(tau_removed, tau_opt)
    roots_new = 1 / tau_new

    est = OLS_energy_after_tau_from_moments(m1, m2, m3, tau_opt)
    true_val = compute_true_energy_from_roots(roots_new, H_scaled, psi0, alpha)
    return tau_new, est, true_val


def adapt_roots(tau, Tk_expvals, alpha, psi0, H_scaled, num_adaptations=1, cutoff=1e-2):
    tau = np.asarray(tau, dtype=float).ravel().copy()
    if tau.size == 0:
        return tau, None, None

    est = None
    true_val = None
    for _ in range(num_adaptations):
        k = np.random.randint(0, tau.size)
        tau, est, true_val = adapt_roots_step(tau, Tk_expvals, alpha, psi0, H_scaled, k, cutoff=cutoff)
    return tau, est, true_val


def evaluate_gols_adapted_vs_kmm(H, init_state, results, shots_ls, cutoff, K,
                                  num_adaptations=20, cache_dir="tk_cache", tag="heisenberg"):
    """Compare standard GOLS, root-adapted GOLS, and KMM at a fixed Krylov dimension K.

    Reuses the per-(shots, cutoff) results and cached Tk data already produced by
    `evaluate_gols_vs_kmm`, so only the additional root-adaptation step is computed here.
    """
    if hasattr(H, "unitaries"):
        _, coeffs = H.unitaries()
        alpha = float(np.sum(coeffs))
        H_scaled = H.to_array() / alpha
    else:
        H_scaled = np.asarray(H, dtype=complex)
        alpha = 1.0

    psi0 = init_state().qs.statevector_array()
    D = results["D"]

    gols_est, gols_true = [], []
    adapted_est, adapted_true = [], []
    kmm_est, kmm_true = [], []
    tau_ls_by_shots, adapted_tau_ls_by_shots = [], []

    for shots in shots_ls:
        res = results[(shots, cutoff)]
        gols_est.append(res["E_gols_ls_estimate"][K])
        gols_true.append(res["E_gols_ls_true"][K])
        kmm_est.append(res["E_kmm_ls_estimate"][K])
        kmm_true.append(res["E_kmm_ls_true"][K])

        Tk_expvals = load_or_compute_tk(H, D, init_state, shots, k_max=2 * D + 1, tag=tag, cache_dir=cache_dir)
        tau = np.asarray(res["tau_ls"][:K], dtype=float)
        tau_adapted, est, true_val = adapt_roots(
            tau, Tk_expvals, alpha, psi0, H_scaled, num_adaptations=num_adaptations, cutoff=cutoff
        )
        adapted_est.append(est)
        adapted_true.append(true_val)
        tau_ls_by_shots.append(tau)
        adapted_tau_ls_by_shots.append(tau_adapted)

    return {
        "shots_ls": shots_ls,
        "K": K,
        "cutoff": cutoff,
        "gols_est": gols_est,
        "gols_true": gols_true,
        "adapted_est": adapted_est,
        "adapted_true": adapted_true,
        "kmm_est": kmm_est,
        "kmm_true": kmm_true,
        # Original tau_ls (up to K) and root-adapted tau_ls, one array per shots
        # value; polynomial roots are `1 / tau`.
        "tau_ls": tau_ls_by_shots,
        "adapted_tau_ls": adapted_tau_ls_by_shots,
    }
