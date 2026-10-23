import numpy as np

from .Lanczos_polynomial_tools import compute_true_energy_clenshaw, compute_true_energy_from_roots
from .krylov import build_H_mats_up_to_r, load_or_compute_tk
from .whitening import moments_from_Hr, solve_gevp


def update_cheb_coeffs_linear(a, tau):
    """Return Chebyshev coefficients for (1 - tau*x) * sum_k a_k T_k(x)."""
    a = np.asarray(a)
    dtype = np.result_type(a.dtype, tau, np.float64)
    a = a.astype(dtype, copy=False)
    K = a.size - 1
    a_new = np.zeros(a.size + 1, dtype=dtype)

    if K == -1:
        return a_new
    if K == 0:
        a_new[0] = a[0]
        a_new[1] = -tau * a[0]
        return a_new

    a_new[0] = a[0] - 0.5 * tau * a[1]
    a_new[1] = a[1] - tau * a[0] - (0.5 * tau * a[2] if a.size >= 3 else 0)

    if K >= 3:
        a_new[2:K] = a[2:K] - 0.5 * tau * (a[1:K-1] + a[3:K+1])

    if K >= 2:
        a_new[K] = a[K] - 0.5 * tau * a[K-1]

    a_new[K + 1] = -0.5 * tau * a[K]
    return a_new


def tau_to_coef(tau):
    tau = np.asarray(tau, dtype=float).ravel()
    coef = np.array([1.0], dtype=complex)
    for t in tau:
        coef = update_cheb_coeffs_linear(coef, float(t))
    return coef


def OLS_tau_from_moments(m1, m2, m3, eps=1e-14):
    U = m3 - m1 * m2
    V = m2 - m1**2
    W = m2**2 - m1 * m3
    Delta = U**2 + 4 * W * V

    if V <= eps:
        return 0.0

    if Delta < 0:
        if Delta > -1e-12:
            Delta = 0.0  
        else:
            return 0.0  

    sqrt_delta = np.sqrt(Delta)
    if abs(W) < eps:
        tau = V / U if abs(U) >= eps else 1.0
    else:
        stable_denominator = U + sqrt_delta
        if abs(stable_denominator) >= eps:
            tau = (2 * V) / stable_denominator
        else:
            tau = (-U + sqrt_delta) / (2 * W)

    # Energy change Delta E = tau * (U * tau - 2 * V) / denom.
    # Energy decreases iff tau * (U * tau - 2 * V) < 0.
    # Negative tau is physically valid when the upper Ritz root theta_2 < 0 (e.g. for singlet states).
    if tau * (U * tau - 2 * V) >= 0:
        return 0.0

    return tau


def OLS_energy_after_tau_from_moments(m1, m2, m3, tau):
    numerator = m1 - 2 * tau * m2 + tau**2 * m3
    denominator = 1 - 2 * tau * m1 + tau**2 * m2
    if abs(denominator) < 1e-14:
        raise ValueError("Denominator is too small, cannot compute energy.")
    return numerator / denominator


def run_ols_step(coef, Hs, alpha, psi0, H_scaled, step, cutoff=1e-2):
    m1, m2, m3 = moments_from_Hr(coef, Hs[0], Hs[1], Hs[2], Hs[3], whiten=True, cutoff=cutoff)

    if step == 0:
        est = m1 * alpha
        true_val = alpha * (psi0.conj() @ H_scaled @ psi0).real
        return coef, est, true_val, 0.0

    tau_opt = OLS_tau_from_moments(m1, m2, m3)
    est = OLS_energy_after_tau_from_moments(m1, m2, m3, tau_opt) * alpha
    coef_new = update_cheb_coeffs_linear(coef, tau_opt)
    true_val = compute_true_energy_clenshaw(coef_new, H_scaled, psi0, alpha)
    return coef_new, est, true_val, tau_opt


def run_kmm_step(Hs, alpha, psi0, H_scaled, cutoff=1e-2):
    evals, evecs_original = solve_gevp(Hs[0], Hs[1], whiten=True, cutoff=cutoff)
    est = evals[0] * alpha
    true_val = compute_true_energy_clenshaw(evecs_original[:, 0], H_scaled, psi0, alpha)
    return est, true_val


def evaluate_gols_vs_kmm(H, D, init_state, shots_ls, cutoffs, cache_dir="tk_cache", tag="heisenberg"):
    if hasattr(H, "unitaries"):
        _, coeffs = H.unitaries()
        alpha = float(np.sum(coeffs))
        H_scaled = H.to_array() / alpha
    else:
        H_scaled = np.asarray(H, dtype=complex)
        alpha = 1.0

    psi0 = init_state().qs.statevector_array()
    eigvals = np.linalg.eigvalsh(H_scaled)
    E0 = float(np.min(eigvals.real))

    results = {}
    for shots in shots_ls:
        Tk_expvals = load_or_compute_tk(H, D, init_state, shots, k_max=2 * D + 3, tag=tag, cache_dir=cache_dir)
        for cutoff in cutoffs:
            coef = np.array([1.0], dtype=float)
            Es_est = []
            Es_true = []
            taus = []
            KMM_Es_est = []
            KMM_Es_true = []

            for step in range(D + 1):
                Hs = build_H_mats_up_to_r(Tk_expvals, len(coef), r_max=3)
                coef, est, true_val, tau_opt = run_ols_step(coef, Hs, alpha, psi0, H_scaled, step, cutoff=cutoff)
                Es_est.append(est)
                Es_true.append(true_val)
                if step > 0:
                    taus.append(tau_opt)

                kmm_est, kmm_true = run_kmm_step(Hs, alpha, psi0, H_scaled, cutoff=cutoff)
                KMM_Es_est.append(kmm_est)
                KMM_Es_true.append(kmm_true)

            results[(shots, float(cutoff))] = {
                "shots": shots,
                "cutoff": float(cutoff),
                "E_gols_ls_estimate": Es_est,
                "E_gols_ls_true": Es_true,
                "E_kmm_ls_estimate": KMM_Es_est,
                "E_kmm_ls_true": KMM_Es_true,
                "tau_ls": taus,
                "coef_ls": coef,
            }

    results["E0"] = E0
    results["alpha"] = alpha
    results["D"] = D
    return results
