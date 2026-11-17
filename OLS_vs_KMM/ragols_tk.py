"""Root-adapted GOLS (RAGOLS) on precomputed Chebyshev moments T_k.

Everything here is classical post-processing of a measured vector
T_k = <psi|T_k(H)|psi>, k = 0..2K+1 (H rescaled so that spec(H) is in [-1, 1]).
The helpers mirror the ones in
`GOLS and KMM comparison based on same Tk data_Rene5_safeguard.ipynb`
(Krylov matrices H^(r), thresholded whitening, safeguarded step), so that RAGOLS
results are directly comparable with the GOLS / sGOLS / KMM histograms.

RAGOLS (paper, Sec. IV C): given roots r = (tau_1, ..., tau_K) in OLS order,
  1. drop the first root tau_1,
  2. compute mean/variance/skewness of the state prod_{i>=2}(1 - tau_i H)|psi>,
  3. append the OLS solution eta for that state: r' = (tau_2, ..., tau_K, eta).
With exact moments E(r') <= E(r); repeating this cyclically is RAGOLS.
Here step 2 uses the whitened H^(r) matrices built from T_k, so one
replacement needs no new measurements.
"""

import numpy as np

from utils import OLS_tau_from_moments, update_cheb_coeffs_linear


# ---------------------------------------------------------------------------
# Krylov matrices and whitening
# ---------------------------------------------------------------------------

def build_Hr_from_Tk(Tk, D, r):
    """H^(r)_{ij} = <psi|T_i T_r T_j|psi> for i, j < D (needs Tk up to 2D+r-2)."""
    Tk = np.asarray(Tk)
    if len(Tk) <= 2 * D + r - 2:
        raise ValueError(f"Need Tk up to index {2 * D + r - 2}, but len(Tk)={len(Tk)}")
    i, j = np.arange(D)[:, None], np.arange(D)[None, :]
    Hr = 0.25 * (Tk[i + j + r] + Tk[np.abs(i + j - r)] + Tk[np.abs(i - j + r)] + Tk[np.abs(i - j - r)])
    return 0.5 * (Hr + Hr.conj().T)


def whitening(H0, cutoff):
    """Thresholded whitening of the Gram matrix H0 (App. E of the paper)."""
    w, U = np.linalg.eigh(0.5 * (H0 + H0.conj().T))
    keep = w >= cutoff * np.max(w)
    if not np.any(keep):
        raise ValueError("All H0 eigenvalues below threshold.")
    w_k, U_k = w[keep], U[:, keep]
    inv_sqrt = 1.0 / np.sqrt(w_k)

    def whiten_op(A):
        B = U_k.conj().T @ (0.5 * (A + A.conj().T)) @ U_k
        return (inv_sqrt[:, None] * B) * inv_sqrt[None, :]

    def to_whitened(a):
        return np.sqrt(w_k) * (U_k.conj().T @ np.asarray(a).reshape(-1))

    return whiten_op, to_whitened


def cheb_moments(coef, Tk, cutoff, eps=1e-14):
    """Power moments (m1, m2, m3) of g(H)|psi>/||.|| for g = sum_k coef_k T_k."""
    D = len(coef)
    whiten_op, to_whitened = whitening(build_Hr_from_Tk(Tk, D, 0), cutoff)
    a = to_whitened(coef)
    den = np.vdot(a, a).real
    if den < eps:
        raise ValueError("Whitened denominator too small.")
    u = [np.vdot(a, whiten_op(build_Hr_from_Tk(Tk, D, r)) @ a).real / den for r in (1, 2, 3)]
    return u[0], 0.5 * (u[1] + 1.0), 0.25 * (u[2] + 3.0 * u[0])


def energy_estimate(coef, Tk, cutoff):
    """Regularized estimate of <g|H|g>/<g|g> from Tk (same convention as the GOLS/KMM notebook)."""
    D = len(coef)
    whiten_op, to_whitened = whitening(build_Hr_from_Tk(Tk, D, 0), cutoff)
    a = to_whitened(coef)
    den = np.vdot(a, a).real
    if den < 1e-14:
        raise ValueError("Whitened denominator too small.")
    return np.vdot(a, whiten_op(build_Hr_from_Tk(Tk, D, 1)) @ a).real / den


def tau_to_coef(taus):
    """Chebyshev coefficients of prod_i (1 - tau_i x)."""
    coef = np.array([1.0])
    for t in np.asarray(taus, dtype=float).ravel():
        coef = update_cheb_coeffs_linear(coef, float(t))
    return coef


# ---------------------------------------------------------------------------
# Single OLS step: optimal or safeguarded
# ---------------------------------------------------------------------------

def ritz_from_moments(m1, m2, m3):
    V = m2 - m1 ** 2
    if V <= 0:
        return None
    c = (m3 - m1 * m2) / (2 * V)
    rho = np.sqrt((c - m1) ** 2 + V)
    return c - rho, c + rho, c


def sample_Tk(mu, shots, rng):
    """Parametric bootstrap replicate of Tk (each T_k, k>=1, is a mean of +-1 outcomes)."""
    Tk = 2 * rng.binomial(shots, (1 + np.clip(mu, -1, 1)) / 2) / shots - 1
    Tk[0] = 1.0
    return Tk


def cheb_moments_batch(coef, Tk_batch, cutoff, eps=1e-14):
    """Vectorized `cheb_moments` over a batch of Tk vectors (shape (B, n)).

    Uses the projection form of the whitened moments (paper Eq. E4):
    u_r = (Pa)^T H^(r) (Pa) / (Pa)^T S (Pa), with P the projector onto the
    retained eigenvectors of S = H^(0). Returns (m1, m2, m3, valid) arrays;
    invalid entries correspond to failed whitening or a vanishing denominator.
    """
    Tk_batch = np.atleast_2d(np.asarray(Tk_batch, dtype=float))
    D = len(coef)
    i, j = np.arange(D)[:, None], np.arange(D)[None, :]

    def Hr(r):
        T = Tk_batch
        M = 0.25 * (T[:, i + j + r] + T[:, np.abs(i + j - r)] + T[:, np.abs(i - j + r)] + T[:, np.abs(i - j - r)])
        return 0.5 * (M + np.swapaxes(M, 1, 2))

    S = Hr(0)
    w, U = np.linalg.eigh(S)
    wmax = w[:, -1:]
    keep = (w >= cutoff * wmax) & (wmax > 0)
    Ua = np.einsum("bji,j->bi", U, np.asarray(coef, dtype=float))   # U^T a
    Pa = np.einsum("bij,bj->bi", U, keep * Ua)                        # U_k U_k^T a
    den = np.einsum("bi,bij,bj->b", Pa, S, Pa)
    valid = keep.any(axis=1) & (den > eps)
    den = np.where(valid, den, 1.0)
    u1, u2, u3 = (np.einsum("bi,bij,bj->b", Pa, Hr(r), Pa) / den for r in (1, 2, 3))
    return u1, 0.5 * (u2 + 1.0), 0.25 * (u3 + 3.0 * u1), valid


def safeguarded_tau(coef, Tk, shots, cutoff, z=3.0, B=100, rng=None, max_invalid=0.05, power_tau=0.0):
    """Safeguarded GOLS step, same rule as `safeguarded_tau` in the Rene5_safeguard notebook.

    zeta = max(theta2_hat, c_hat + z * sd(c_hat^(b))) with B parametric-bootstrap
    replicates of Tk; falls back to `power_tau` if the moments give no step.
    The bootstrap is evaluated in one batched call (`cheb_moments_batch`).
    """
    if rng is None:
        rng = np.random.default_rng()
    try:
        rv = ritz_from_moments(*cheb_moments(coef, Tk, cutoff))
    except (ValueError, ZeroDivisionError):
        rv = None
    if rv is None:
        return power_tau
    _, theta2, c = rv

    mu = np.asarray(Tk, dtype=float)
    Tb = 2 * rng.binomial(shots, (1 + np.clip(mu, -1, 1)) / 2, size=(B, mu.size)) / shots - 1
    Tb[:, 0] = 1.0
    m1, m2, m3, valid = cheb_moments_batch(coef, Tb, cutoff)
    V = m2 - m1 ** 2
    ok = valid & (V > 0)
    midpoints = (m3[ok] - m1[ok] * m2[ok]) / (2 * V[ok])
    if midpoints.size < (1 - max_invalid) * B:
        return power_tau

    zeta = max(theta2, c + z * np.std(midpoints))
    if abs(zeta) < 1e-8:
        zeta = 1e-8
    return 1.0 / zeta


def ols_step_tau(coef, Tk, cutoff, safeguard=False, shots=None, z=3.0, B=100, rng=None):
    """tau of the next (I - tau H) factor for the state g(H)|psi>, g = sum coef_k T_k."""
    if safeguard:
        if shots is None:
            raise ValueError("Safeguarded step needs `shots`.")
        return safeguarded_tau(coef, Tk, shots, cutoff, z=z, B=B, rng=rng)
    try:
        return OLS_tau_from_moments(*cheb_moments(coef, Tk, cutoff))
    except (ValueError, ZeroDivisionError):
        return 0.0


# ---------------------------------------------------------------------------
# GOLS and RAGOLS
# ---------------------------------------------------------------------------

def gols_taus(Tk, K, cutoff, **step_kwargs):
    """Greedy OLS roots tau_1..tau_K (in OLS order) from one Tk vector."""
    taus, coef = [], np.array([1.0])
    for _ in range(K):
        tau = ols_step_tau(coef, Tk, cutoff, **step_kwargs)
        taus.append(tau)
        coef = update_cheb_coeffs_linear(coef, tau)
    return np.array(taus)


def ragols(taus, Tk, n_replacements, cutoff, *, accept_if_lower=False, true_energy=None,
           record=False, **step_kwargs):
    """Cyclic OLS root adaptation of the degree-K polynomial prod_i (1 - tau_i H).

    Each replacement drops the first root, recomputes the OLS root for the
    remaining degree-(K-1) polynomial from Tk, and appends it at the end (paper Eq. 79).
    One replacement = one "root adaptation repetition" in the paper's Fig. 7.

    accept_if_lower : keep a replacement only if the Tk-estimated energy does not
        increase. With exact moments this never rejects (OLS can always refill the
        removed root); with noisy Tk it enforces a monotone *estimated* energy.
    true_energy : optional callable coef -> exact energy, used only when record=True.
    record : if True also return per-replacement estimated (and true) energies.
    """
    taus = np.asarray(taus, dtype=float).copy()
    if taus.size == 0:
        return (taus, [], []) if record else taus

    def est(t):
        try:
            return energy_estimate(tau_to_coef(t), Tk, cutoff)
        except (ValueError, np.linalg.LinAlgError):
            return np.nan

    E_cur = est(taus) if (accept_if_lower or record) else None
    est_path = [E_cur] if record else None
    true_path = [true_energy(tau_to_coef(taus))] if (record and true_energy) else None

    for _ in range(n_replacements):
        rest = taus[1:]
        eta = ols_step_tau(tau_to_coef(rest), Tk, cutoff, **step_kwargs)
        cand = np.append(rest, eta)
        if accept_if_lower:
            E_new = est(cand)
            if np.isfinite(E_new) and E_new <= E_cur + 1e-15:
                taus, E_cur = cand, E_new
            else:
                taus = np.append(rest, taus[0])  # keep the old root but still cycle
        else:
            taus = cand
            if record:
                E_cur = est(taus)
        if record:
            est_path.append(E_cur)
            if true_path is not None:
                true_path.append(true_energy(tau_to_coef(taus)))

    return (taus, est_path, true_path) if record else taus


# ---------------------------------------------------------------------------
# KMM and exact (true) energies
# ---------------------------------------------------------------------------

def kmm(Tk, degree, cutoff):
    """KMM at Krylov dimension D = degree + 1: (estimated energy, Chebyshev coefficients)."""
    D = degree + 1
    w, U = np.linalg.eigh(build_Hr_from_Tk(Tk, D, 0))
    keep = w >= cutoff * np.max(w)
    W = U[:, keep] / np.sqrt(w[keep])
    evals, y = np.linalg.eigh(W.T @ build_Hr_from_Tk(Tk, D, 1) @ W)
    return evals[0], W @ y[:, 0]


def true_energy_cheb(coef, H, psi0):
    """Exact <g|H|g>/<g|g> for g = sum_k coef_k T_k(H) psi0 (H dense or sparse)."""
    coef = np.asarray(coef, dtype=float)
    t_prev, t_cur = psi0, H @ psi0
    out = coef[0] * psi0 + (coef[1] * t_cur if coef.size > 1 else 0)
    for c in coef[2:]:
        t_prev, t_cur = t_cur, 2 * (H @ t_cur) - t_prev
        out = out + c * t_cur
    return np.vdot(out, H @ out).real / np.vdot(out, out).real


# ---------------------------------------------------------------------------
# One Tk repetition -> all methods, all degrees (for parallel histograms)
# ---------------------------------------------------------------------------

_WORKER = {}


def init_worker(H, psi0):
    """ProcessPool initializer: ship the (sparse) Hamiltonian and initial state once per process."""
    _WORKER["H"], _WORKER["psi0"] = H, psi0


def process_rep(Tk, *, K, cutoff, n_replacements, shots, z=3.0, B=100, seed=0,
                safeguard=True, accept_if_lower=False, H=None, psi0=None):
    """GOLS, KMM, RAGOLS (+ sGOLS, RAsGOLS if safeguard) for one Tk vector.

    Returns {method: (est[0..K], true[0..K])}. Degree 0 is the initial state.
    RAGOLS at degree k starts from the first k GOLS roots and applies
    `n_replacements` cyclic OLS root replacements using the same Tk.
    """
    H = _WORKER["H"] if H is None else H
    psi0 = _WORKER["psi0"] if psi0 is None else psi0
    rng = np.random.default_rng(seed)
    E_init = np.vdot(psi0, H @ psi0).real

    def est_true(coef):
        try:
            e = energy_estimate(coef, Tk, cutoff)
        except (ValueError, np.linalg.LinAlgError):
            e = np.nan
        return e, true_energy_cheb(coef, H, psi0)

    out = {}
    variants = [("gols", {})]
    if safeguard:
        variants.append(("gols_safeguard", dict(safeguard=True, shots=shots, z=z, B=B, rng=rng)))
    for name, kw in variants:
        taus = gols_taus(Tk, K, cutoff, **kw)
        g = [(Tk[1], E_init)] + [est_true(tau_to_coef(taus[:k])) for k in range(1, K + 1)]
        ra = [(Tk[1], E_init)] + [
            est_true(tau_to_coef(ragols(taus[:k], Tk, n_replacements, cutoff,
                                        accept_if_lower=accept_if_lower, **kw)))
            for k in range(1, K + 1)]
        out[name] = tuple(map(list, zip(*g)))
        out[name.replace("gols", "gols_adapted") if name == "gols" else "gols_safeguard_adapted"] = tuple(map(list, zip(*ra)))

    km = []
    for k in range(K + 1):
        try:
            e, c = kmm(Tk, k, cutoff)
            km.append((e, true_energy_cheb(c, H, psi0)))
        except (ValueError, np.linalg.LinAlgError):
            km.append((np.nan, np.nan))
    out["kmm"] = tuple(map(list, zip(*km)))
    return out
