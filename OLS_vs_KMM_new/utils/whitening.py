import numpy as np
import scipy.linalg


def hermitize(A):
    """Ensure matrix is strictly Hermitian."""
    return 0.5 * (A + A.conj().T)


def get_whitening_transform(H0, cutoff=1e-2):
    """Project and scale a metric matrix into a numerically stable whitened basis."""
    H0h = hermitize(H0)
    w, U = np.linalg.eigh(H0h)

    wmax = float(np.max(w))
    thr = cutoff * wmax
    keep = w >= thr

    if np.count_nonzero(keep) == 0:
        raise ValueError(f"All H0 eigenvalues below threshold {thr:g}. Lower cutoff or increase shots.")

    w_k = w[keep]
    U_k = U[:, keep]
    inv_sqrt_w = 1.0 / np.sqrt(w_k)

    def whiten_op(A):
        B = U_k.conj().T @ hermitize(A) @ U_k
        return (inv_sqrt_w[:, None] * B) * inv_sqrt_w[None, :]

    def to_whitened(a):
        return np.sqrt(w_k) * (U_k.conj().T @ np.asarray(a).reshape(-1))

    def to_original(y):
        return U_k @ (inv_sqrt_w[:, None] * y)

    info = {
        "D_in": int(H0.shape[0]),
        "D_kept": int(w_k.size),
        "eigmin_kept": float(np.min(w_k)),
        "eigmax_kept": float(np.max(w_k)),
        "cond_kept": float(np.max(w_k) / np.min(w_k)),
        "threshold": float(thr),
    }

    return whiten_op, to_whitened, to_original, info


def solve_gevp(H0, H1, whiten=True, cutoff=1e-2):
    """Solve the generalized eigenvalue problem H1 x = λ H0 x."""
    if not whiten:
        H0h = hermitize(H0)
        H1h = hermitize(H1)
        return scipy.linalg.eigh(H1h, H0h)

    whiten_op, _, to_original, _ = get_whitening_transform(H0, cutoff)
    evals, y = np.linalg.eigh(whiten_op(H1))
    evecs_original = to_original(y)
    return evals, evecs_original


def moments_from_Hr(a, H0, H1, H2, H3, *, scale=1.0, eps=1e-14, whiten=False, cutoff=1e-2, return_info=False):
    """Compute moments <H^r> from H^(r) matrices."""
    info = {}
    a = np.asarray(a).reshape(-1)

    if not whiten:
        H0h, H1h, H2h, H3h = map(hermitize, (H0, H1, H2, H3))
        den = np.vdot(a, H0h @ a).real
        if abs(den) < eps:
            raise ValueError(f"a^† H0 a is too small: {den:g}.")

        u1 = np.vdot(a, H1h @ a) / den
        u2 = np.vdot(a, H2h @ a) / den
        u3 = np.vdot(a, H3h @ a) / den
        info.update({"den": float(den), "mode": "raw"})
    else:
        whiten_op, to_whitened, _, w_info = get_whitening_transform(H0, cutoff)
        a_w = to_whitened(a)
        den = np.vdot(a_w, a_w).real
        if den < eps:
            raise ValueError(f"Whitened denominator too small: {den:g}. Increase cutoff/shots.")

        u1 = np.vdot(a_w, whiten_op(H1) @ a_w) / den
        u2 = np.vdot(a_w, whiten_op(H2) @ a_w) / den
        u3 = np.vdot(a_w, whiten_op(H3) @ a_w) / den

        info.update(w_info)
        info.update({"mode": "whiten", "cutoff": float(cutoff), "den": float(den)})

    m1 = float(np.real(u1)) * scale
    m2 = float(np.real(0.5 * (u2 + 1.0))) * scale**2
    m3 = float(np.real(0.25 * (u3 + 3.0 * u1))) * scale**3

    if return_info:
        return m1, m2, m3, info
    return m1, m2, m3
