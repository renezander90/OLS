"""
********************************************************************************
* Copyright (c) 2025 the Qrisp authors
*
* This program and the accompanying materials are made available under the
* terms of the Eclipse Public License 2.0 which is available at
* http://www.eclipse.org/legal/epl-2.0.
*
* This Source Code may also be made available under the following Secondary
* Licenses when the conditions for such availability set forth in the Eclipse
* Public License, v. 2.0 are satisfied: GNU General Public License, version 2
* with the GNU Classpath Exception which is
* available at https://www.gnu.org/software/classpath/license.html.
*
* SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
********************************************************************************
"""

import numpy as np
from numpy.polynomial import Polynomial, Chebyshev
from qrisp.lanczos import build_S_H_from_Tk
import scipy

#
# helper functions
#

def regularize_S_H(S, H_mat, cutoff=1e-2):
    r"""
    Regularize the overlap matrix $\mathbf{S}$ by retaining only eigenvectors with sufficiently large eigenvalues and project the Hamiltonian matrix $\mathbf{H}$ (``H_mat``) accordingly.

    This function applies a spectral cutoff: only directions in the Krylov subspace with eigenvalues
    above ``cutoff * max_eigenvalue`` are kept. Both the overlap matrix ($\mathbf{S}$) and the Hamiltonian matrix ($\mathbf{H}$)
    are projected onto this reduced subspace, ensuring numerical stability for subsequent
    generalized eigenvalue calculations.
    
    Parameters
    ----------
    S : ndarray
        Overlap matrix.
    H_mat : ndarray
        Hamiltonian matrix.
    cutoff : float
        Eigenvalue threshold for regularizing $\mathbf{S}$.

    Returns
    -------
    S_reg : ndarray
        Regularized overlap matrix.
    H_reg : ndarray
        Regularized Hamiltonian matrix in Krylov subspace.
    U : ndarray

    """
    eigvals, eigvecs = np.linalg.eigh(S)
    max_eigval = eigvals.max()
    threshold = cutoff * max_eigval
    mask = eigvals > threshold
    U = eigvecs[:, mask]
    S_reg = U.T @ S @ U
    H_reg = U.T @ H_mat @ U
    return S_reg, H_reg, U


def polyvalm(poly, A, from_roots=False):
    # given polynomial p(x) compute p(A)
    if from_roots:
        roots = poly
    else:
        roots = poly.roots()
    I = np.eye(A.shape[0])
    res = np.eye(A.shape[0])
    for i in range(len(roots)):
        res = (A - roots[i]*I) @ res
    return res


def compute_true_energy(coef, H_scaled, psi0, alpha):
    cheb = np.polynomial.Chebyshev(coef)
    psi = polyvalm(cheb, H_scaled) @ psi0
    psi = psi / np.linalg.norm(psi)
    E_true = alpha * (psi.conj() @ H_scaled @ psi).real
    return E_true


def compute_true_energy_from_roots(roots, H_scaled, psi0, alpha):
    psi = polyvalm(roots, H_scaled, from_roots=True) @ psi0
    psi = psi / np.linalg.norm(psi)
    E_true = alpha * (psi.conj() @ H_scaled @ psi).real
    return E_true


def compute_true_energy_clenshaw(coef, H_scaled, psi0, alpha):
    psi = cheb_matvec_clenshaw(H_scaled, coef, psi0)
    psi = psi / np.linalg.norm(psi)
    E_true = alpha * (psi.conj() @ H_scaled @ psi).real
    return E_true


def cheb_matvec_clenshaw(A, coeffs, psi, interval=None, half_c0=False):
    """
    Compute y = p(A) @ psi for a Chebyshev expansion using Clenshaw recurrence.

    Parameters
    ----------
    A : (n, n) ndarray
        Square matrix.
    coeffs : array_like, shape (m+1,)
        Chebyshev coefficients in increasing order:
        coeffs[k] multiplies T_k.
    psi : (n,) or (n, nrhs) ndarray
        Right-hand side vector, or a block of vectors.
    interval : tuple (a, b), optional
        If given, interpret the basis as shifted Chebyshev polynomials
        T_k((2x - (a+b)) / (b-a)).
        If None, use the standard basis T_k(x) on [-1, 1].
    half_c0 : bool, optional
        If True, interpret the series as
            p(x) = coeffs[0]/2 + sum_{k=1}^m coeffs[k] T_k(...)
        If False, interpret it as
            p(x) = sum_{k=0}^m coeffs[k] T_k(...)

    Returns
    -------
    y : ndarray
        The vector/block p(A) @ psi.
    """
    A = np.asarray(A)
    coeffs = np.atleast_1d(np.asarray(coeffs))
    psi = np.asarray(psi)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        print(A.shape)
        raise ValueError("A must be a square matrix.")
    if psi.ndim not in (1, 2):
        raise ValueError("psi must be a vector or a 2D block of vectors.")
    if psi.shape[0] != A.shape[0]:
        raise ValueError("Incompatible shapes between A and psi.")

    dtype = np.result_type(A.dtype, coeffs.dtype, psi.dtype, np.float64)
    A = A.astype(dtype, copy=False)
    coeffs = coeffs.astype(dtype, copy=False)
    psi = psi.astype(dtype, copy=False)

    if interval is None:
        def M(v):
            return A @ v
    else:
        a, b = interval
        if not np.isfinite(a) or not np.isfinite(b) or a == b:
            raise ValueError("interval must be a finite pair (a, b) with a != b.")
        alpha = 2.0 / (b - a)
        beta = -(a + b) / (b - a)

        # M(v) = A_hat @ v, where A_hat = (2A - (a+b)I)/(b-a)
        def M(v):
            return alpha * (A @ v) + beta * v

    m = len(coeffs) - 1
    if m < 0:
        return np.zeros_like(psi, dtype=dtype)

    c0 = 0.5 * coeffs[0] if half_c0 else coeffs[0]
    if m == 0:
        return c0 * psi

    bkp1 = np.zeros_like(psi, dtype=dtype)  # b_{k+1}
    bkp2 = np.zeros_like(psi, dtype=dtype)  # b_{k+2}

    for k in range(m, 0, -1):
        bk = 2.0 * M(bkp1) - bkp2 + coeffs[k] * psi
        bkp2, bkp1 = bkp1, bk

    return M(bkp1) - bkp2 + c0 * psi


def find_lanczos_polynomial(H_reg, S_reg, U):
    # Solve generalized eigenvalue problem
    eigvals, eigvecs = scipy.linalg.eigh(H_reg, S_reg)

    idx = np.argsort(eigvals)
    eigvals_sorted = eigvals[idx].real
    # print('Eigen energies:', eigvals_sorted*alpha)
    eigvecs_sorted = eigvecs[:,idx].T

    # Coefficients in Chebyshev basis
    a = U @ eigvecs_sorted[0]
    poly_a = Chebyshev(a)
    return poly_a, eigvals_sorted[0]

#
# Evaluate data
# 

def evaluate_lanczos_data(expvals_data, H, psi0, cutoff=1e-2):

    repetitions = len(expvals_data)
    D = len(expvals_data[0][0]) // 2

    H_arr = H.to_array()

    polynomials_data = dict()
    energies_data = dict()
    energies_data_lanczos = dict() # Energies from solving (regularized) generalized eigenvalue problem

    for i in range(repetitions):

        polynomials_data[i] = []
        energies_data[i] = []
        energies_data_lanczos[i] = []

        for expvals in expvals_data[i]:
            polynomials = []
            energies = []
            energies_lanczos = []
            for k in range(1, D):
                S, H_mat = build_S_H_from_Tk(expvals, k)
                S_reg, H_reg, U = regularize_S_H(S, H_mat, cutoff=cutoff)
                poly, E_lanczos = find_lanczos_polynomial(H_reg, S_reg, U)

                psi = polyvalm(poly, H_arr) @ psi0
                psi = psi / np.linalg.norm(psi)
                E = (psi.conj() @ H_arr @ psi).real
                polynomials.append(poly)
                energies.append(E)
                energies_lanczos.append(E_lanczos)
            polynomials_data[i].append(polynomials)
            energies_data[i].append(energies)
            energies_data_lanczos[i].append(energies_lanczos)

    return polynomials_data, energies_data
