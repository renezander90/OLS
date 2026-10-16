import numpy as np
import scipy as sp
from scipy import optimize
from scipy.linalg import eigh
import scipy.sparse as sp_sparse
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt
from functools import reduce

def generate_random_Hamiltonian(L):
    dim = 2 ** L
    # Each entry is standard normal distribution
    A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    H = (A + A.conjugate().T) / 2.0
    return H

def heisenberg_hamiltonian_sparse(L, delta=1.0, J=1.0, B=0.5, periodic=True):
    """
    Construct the transverse field Heisenberg Hamiltonian as a SciPy sparse CSR matrix.

    H = J * sum_{<i,j>} ( σx_i σx_j + σy_i σy_j + delta * σz_i σz_j ) + B * sum_{i}Z_i

    Parameters
    ----------
    L : int
        Number of sites.
    delta : float
        Anisotropy parameter Δ.
    J : float
        Overall coupling constant.
    B : float
        Magnetic field strength.
    periodic : bool
        If True, use periodic boundary conditions.

    Returns
    -------
    H : scipy.sparse.csr_matrix (complex)
        Sparse Hamiltonian matrix.
    """
    # Pauli matrices in CSR format
    sx = sp_sparse.csr_matrix([[0, 1],
                               [1, 0]], dtype=complex)
    sy = sp_sparse.csr_matrix([[0, -1j],
                               [1j, 0]], dtype=complex)
    sz = sp_sparse.csr_matrix([[1, 0],
                               [0, -1]], dtype=complex)
    I2 = sp_sparse.eye(2, dtype=complex, format='csr')

    dim = 2**L
    H = sp_sparse.csr_matrix((dim, dim), dtype=complex)

    def kron_all_sparse(ops):
        """Kronecker product of a list of single-site sparse operators."""
        return reduce(lambda a, b: sp_sparse.kron(a, b, format='csr'), ops)

    if periodic is True:
        bonds = [(i, (i + 1) % L) for i in range(L)]
    else:
        bonds = [(i, i + 1) for i in range(L - 1)]

    # Sum over bonds
    for i, j in bonds:
        # Sx_i Sx_j term
        ops = [I2] * L
        ops[i] = sx
        ops[j] = sx
        H = H + J * kron_all_sparse(ops)

        # Sy_i Sy_j term
        ops = [I2] * L
        ops[i] = sy
        ops[j] = sy
        H = H + J * kron_all_sparse(ops)

        # delta * Sz_i Sz_j term
        ops = [I2] * L
        ops[i] = sz
        ops[j] = sz
        H = H + (J * delta) * kron_all_sparse(ops)

    for i in range(L):
        # B * Z_i term (transverse field in X, matches original definition)
        ops = [I2] * L
        ops[i] = sx
        H = H + B * kron_all_sparse(ops)
    return H.tocsr()

sparse_heisenberg_hamiltonian = heisenberg_hamiltonian_sparse

def heisenberg_hamiltonian(L, delta=1.0, J=1.0, B=0.5, periodic=True, sparse=False):
    """
    Construct the transverse field Heisenberg Hamiltonian.

    H = J * sum_{<i,j>} ( σx_i σx_j + σy_i σy_j + delta * σz_i σz_j ) + B * sum_{i}Z_i

    Parameters
    ----------
    L : int
        Number of sites.
    delta : float
        Anisotropy parameter Δ.
    J : float
        Overall coupling constant.
    B : float
        Magnetic field strength.
    periodic : bool
        If True, use periodic boundary conditions.
    sparse : bool, default=False
        If True, return a scipy.sparse.csr_matrix.

    Returns
    -------
    H : (2**L, 2**L) ndarray or csr_matrix (complex)
        Hamiltonian matrix.
    """
    if sparse:
        return heisenberg_hamiltonian_sparse(L, delta=delta, J=J, B=B, periodic=periodic)

    # Pauli matrices
    sx = np.array([[0, 1],
                   [1, 0]], dtype=complex)
    sy = np.array([[0, -1j],
                   [1j, 0]], dtype=complex)
    sz = np.array([[1, 0],
                   [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    dim = 2**L
    H = np.zeros((dim, dim), dtype=complex)

    def kron_all(ops):
        """Kronecker product of a list of single-site operators."""
        return reduce(np.kron, ops)

    if periodic is True:
        bonds = [(i, (i + 1) % L) for i in range(L)]
    else:
        bonds = [(i, i + 1) for i in range(L - 1)]

    # Sum over bonds
    for i, j in bonds:
        # Sx_i Sx_j term
        ops = [I2] * L
        ops[i] = sx
        ops[j] = sx
        H += J * kron_all(ops)

        # Sy_i Sy_j term
        ops = [I2] * L
        ops[i] = sy
        ops[j] = sy
        H += J * kron_all(ops)

        # delta * Sz_i Sz_j term
        ops = [I2] * L
        ops[i] = sz
        ops[j] = sz
        H += J * delta * kron_all(ops)
        
    for i in range(L):
        # B * Z_i term
        ops = [I2] * L
        ops[i] = sx
        H += B * kron_all(ops)
    return H

def rescale_Hamiltonian_spectrum(H, new_min=-1.0, new_max=1.0):
    if sp_sparse.issparse(H):
        val_min = np.real(eigsh(H, k=1, which='SA', return_eigenvectors=False)[0])
        val_max = np.real(eigsh(H, k=1, which='LA', return_eigenvectors=False)[0])
        scale = (new_max - new_min) / (val_max - val_min)
        I_s = sp_sparse.eye(H.shape[0], dtype=H.dtype, format='csr')
        H_rescaled = scale * H + (new_min - val_min * scale) * I_s
        return H_rescaled
    else:
        vals, _ = np.linalg.eigh(H)
        old_min = vals.min()
        old_max = vals.max()
        # Linear rescaling
        H_rescaled = (H - old_min * np.eye(H.shape[0])) * (new_max - new_min) / (old_max - old_min) + new_min * np.eye(H.shape[0])
        return H_rescaled

def generate_random_state(L):
    dim = 2 ** L
    state = np.random.randn(dim) + 1j * np.random.randn(dim)
    # Normalize the state vector
    state /= np.linalg.norm(state)
    return state

def singlet_product_state(L: int) -> np.ndarray:
    """
    Construct the tensor product of singlets
    |Singlet> = 2^{-L/4} (|10> - |01>)^{⊗ L/2}
    on L qubits (L must be even).

    Returns
    -------
    psi : (2**L,) complex ndarray
        Normalized state vector in the computational basis.
    """
    if L % 2 != 0:
        raise ValueError("L must be even to form L/2 singlet pairs.")

    # Single two-qubit singlet (|10> - |01>)/sqrt(2) in basis |00>,|01>,|10>,|11>
    singlet_2 = np.array([0, -1, 1, 0], dtype=complex) / np.sqrt(2)

    # Tensor product of L/2 copies
    def kron(a, b):
        return np.kron(a, b)

    psi = reduce(kron, [singlet_2] * (L // 2))

    # Should already be normalized, but just to be safe:
    psi /= np.linalg.norm(psi)

    return psi

def energy_moments_from_eigenbasis(lambdas, F):
    """
    Compute mean (E), variance (V), and skewness (S) of distribution F.
    
    E = Σ λᵢ Fᵢ
    V = Σ (λᵢ - E)² Fᵢ
    S = Σ (λᵢ - E)³ Fᵢ / V^(3/2)
    """
    E = np.sum(lambdas * F)
    V = np.sum((lambdas - E)**2 * F)
    
    if V > 1e-12:
        S = np.sum((lambdas - E)**3 * F) / (V**(3/2))
    else:
        S = 0.0
    
    return E, V, S

def eigenbasis_probabilities(states, eigvecs):
    """Return |<phi_i|psi_k>|^2 for each step k."""
    stacked = np.column_stack(states)
    overlaps = np.abs(eigvecs.conj().T @ stacked) ** 2
    return overlaps.T

def expectation(O, psi):
    psi = np.asarray(psi).ravel()
    return np.real(np.vdot(psi, O @ psi))

def skewness(H, psi):
    psi = np.asarray(psi).ravel()
    v1 = np.asarray(H @ psi).ravel()
    v2 = np.asarray(H @ v1).ravel()
    v3 = np.asarray(H @ v2).ravel()
    E = np.real(np.vdot(psi, v1))
    M_2 = np.real(np.vdot(psi, v2))
    M_3 = np.real(np.vdot(psi, v3))
    V = M_2 - E**2
    if V > 1e-12:
        return (M_3 - 3 * E * V - E**3) / (np.sqrt(V)**3)
    else:
        return 0.0

def commutator(A, B):
    return A@B-B@A

def state_to_dm(psi):
    # Ensure column vector
    state = psi.reshape(-1, 1)
    return state @ state.conj().T

def fidelity(psi, phi):
    return abs(np.vdot(psi, phi))**2/abs((np.vdot(psi, psi))*abs(np.vdot(phi, phi)))

def OLS_tau_from_moments(m1, m2, m3, eps=1e-14):
    """Return the energy-minimizing tau for (I - tau H)|psi>.

    The stationary condition for
    E(tau) = (m1 - 2 tau m2 + tau**2 m3)
             / (1 - 2 tau m1 + tau**2 m2)
    is W tau**2 + U tau - V = 0, where
    U = m3 - m1*m2, V = m2 - m1**2, W = m2**2 - m1*m3.
    The expression below is the numerically stable positive root.
    """
    U = m3 - m1 * m2
    V = m2 - m1**2
    W = m2**2 - m1 * m3
    Delta = U**2 + 4 * W * V

    if V <= eps:
        return 0.0

    """ if Delta < 0:
        if Delta > -1e-12:
            Delta = 0.0  
        else:
            return 0.0  """ 

    sqrt_delta = np.sqrt(Delta)
    if abs(W) < eps:
        tau = V / U if abs(U) >= eps else 1.0
    else:
        stable_denominator = U + sqrt_delta
        if abs(stable_denominator) >= eps:
            tau = (2 * V) / stable_denominator
        else:
            tau = (-U + sqrt_delta) / (2 * W)


    """ if tau <= 0 or tau * (U * tau - 2 * V) >= 0:
        return 0.0 """

    return tau

def OLS_tau_from_moments_bad(m1, m2, m3, eps=1e-14):
    """Return the energy-minimizing tau for (I - tau H)|psi>.

    The stationary condition for
    E(tau) = (m1 - 2 tau m2 + tau**2 m3)
             / (1 - 2 tau m1 + tau**2 m2)
    is W tau**2 + U tau - V = 0, where
    U = m3 - m1*m2, V = m2 - m1**2, W = m2**2 - m1*m3.
    The expression below is the numerically stable positive root.
    """
    U = m3 - m1 * m2
    V = m2 - m1**2
    W = m2**2 - m1 * m3
    Delta = U**2 + 4 * W * V

    if V <= eps:
        return 0.0

    """ if Delta < 0:
        if Delta > -1e-12:
            Delta = 0.0  
        else:
            return 0.0  """ 

    sqrt_delta = np.sqrt(Delta)
    if abs(W) < eps:
        tau = V / U if abs(U) >= eps else 1.0
    else:
        stable_denominator = U - sqrt_delta
        if abs(stable_denominator) >= eps:
            tau = (2 * V) / stable_denominator
        else:
            tau = (-U - sqrt_delta) / (2 * W)


    """ if tau <= 0 or tau * (U * tau - 2 * V) >= 0:
        return 0.0 """

    return tau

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

def OLS_energy_after_tau_from_moments(m1, m2, m3, tau):
    numerator = m1 - 2 * tau * m2 + tau**2 * m3
    denominator = 1 - 2 * tau * m1 + tau**2 * m2
    if abs(denominator) < 1e-14:
        raise ValueError("Denominator is too small, cannot compute energy.")
    E_min = numerator / denominator
    return E_min

def centered_tau_from_moments(m1, m2, m3, eps=1e-14):
    """Return the energy-minimizing step tau_eff using the centered Hamiltonian H - <E>.

    The centered moments of H - <E> are:
    m1_c = 0
    m2_c = m2 - m1**2 = V
    m3_c = m3 - 3*m1*m2 + 2*m1**3
    and the stationary condition reduces to m2_c**2 tau_c**2 + m3_c tau_c - m2_c = 0.
    """
    E_curr = m1
    m2_c = m2 - m1**2
    m3_c = m3 - 3.0 * m1 * m2 + 2.0 * (m1**3)
    if m2_c <= eps:
        return 0.0, 0.0, E_curr
    Delta_c = m3_c**2 + 4.0 * (m2_c**3)
    if Delta_c < 0:
        Delta_c = 0.0
    sqrt_delta = np.sqrt(Delta_c)
    denom = m3_c + sqrt_delta
    if abs(denom) < eps:
        tau_c = 0.0
    else:
        tau_c = (2.0 * m2_c) / denom
    norm_factor = 1.0 + tau_c * E_curr
    tau_eff = (tau_c / norm_factor) if abs(norm_factor) >= eps else 0.0
    return tau_eff, tau_c, E_curr

def OLS_tau_centered(H, psi):
    """
    Perform 1 iteration of OLS using the centered Hamiltonian H - <E> at this step.
    """
    psi = np.asarray(psi).ravel()
    E_curr = np.real(np.vdot(psi, H @ psi))
    H_c_psi = np.asarray(H @ psi).ravel() - E_curr * psi
    v2_c = np.asarray(H @ H_c_psi).ravel() - E_curr * H_c_psi
    v3_c = np.asarray(H @ v2_c).ravel() - E_curr * v2_c

    m2_c = np.real(np.vdot(psi, v2_c))
    m3_c = np.real(np.vdot(psi, v3_c))

    Delta_c = m3_c**2 + 4.0 * (m2_c**3)
    if Delta_c < 0:
        Delta_c = 0.0
    tau_c = (2.0 * m2_c) / (m3_c + np.sqrt(Delta_c)) if (m3_c + np.sqrt(Delta_c)) > 1e-14 else 0.0

    psi_new = psi - tau_c * H_c_psi
    psi_new = psi_new / np.linalg.norm(psi_new)
    E_min = np.real(np.vdot(psi_new, H @ psi_new))
    return tau_c, psi_new, E_min


def OLS_tau(H, psi):
    """
    Perform 1 iteration of OLS (for energy optimization) in tau-parameterization

    Args:
        H : array or sparse matrix
            Hamiltonian matrix.
        psi : array
            Initial state vector.
    """
    psi = np.asarray(psi).ravel()
    v1 = np.asarray(H @ psi).ravel()
    v2 = np.asarray(H @ v1).ravel()
    v3 = np.asarray(H @ v2).ravel()

    # Compute moments
    M1 = np.real(np.vdot(psi, v1))
    M2 = np.real(np.vdot(psi, v2))
    M3 = np.real(np.vdot(psi, v3))
    
    tau_opt = OLS_tau_from_moments(M1, M2, M3)

    # Update state: |Ψ'⟩ = (I - τH)|Ψ⟩ normalized
    psi_new = psi - tau_opt * v1
    psi_new = psi_new / np.linalg.norm(psi_new)
    
    # Compute final energy
    E_min = np.real(np.vdot(psi_new, H @ psi_new))
    
    return tau_opt, psi_new, E_min

def OLS_tau_F(H, psi, E0=None):
    if E0 is None:
        if sp_sparse.issparse(H):
            E0 = np.real(eigsh(H, k=1, which='SA', return_eigenvectors=False)[0])
        else:
            E0 = sp.linalg.eigh(H, eigvals_only=True)[0]

    psi = np.asarray(psi).ravel()
    v1 = np.asarray(H @ psi).ravel()
    v2 = np.asarray(H @ v1).ravel()

    M1 = np.real(np.vdot(psi, v1))
    M2 = np.real(np.vdot(psi, v2))
    delta = M1 - E0
    tau_opt = delta / (M2 - M1 * E0)
    psi_new = psi - tau_opt * v1
    psi_new = psi_new / np.linalg.norm(psi_new)
    E_min = np.real(np.vdot(psi_new, H @ psi_new))

    return tau_opt, psi_new, E_min

def generalized_optimal_polynomial(H, psi0, m, tol=1e-12):
    psi0 = np.asarray(psi0, dtype=complex).ravel()
    psi0 = psi0 / np.linalg.norm(psi0)

    # moments mu_k = <psi0|H^k|psi0>, k=0..2m-1 computed via vector matrix-vector products
    mu = np.empty(2*m, dtype=complex)
    v = psi0.copy()
    mu[0] = np.vdot(psi0, v)
    for k in range(1, 2*m):
        v = np.asarray(H @ v).ravel()
        mu[k] = np.vdot(psi0, v)
    mu = np.real_if_close(mu, tol=1000)  # drop tiny imaginaries safely

    # Hankel matrices: N_{ij}=mu_{i+j}, M_{ij}=mu_{i+j+1}
    N = np.fromfunction(lambda i, j: mu[i+j], (m, m), dtype=int)
    M = np.fromfunction(lambda i, j: mu[i+j+1], (m, m), dtype=int)
    N = 0.5*(N+N.T); M = 0.5*(M+M.T)     # symmetrize defensively

    # Solve generalized Hermitian EVP
    vals, vecs = eigh(M, N)              # sorted ascending by default (SciPy)
    lambda_min = vals[0]
    a = vecs[:, 0]

    # N-normalize coefficients
    nrm = np.sqrt(np.real(a.conj().T @ (N @ a)))
    if nrm < tol:
        raise np.linalg.LinAlgError("N-norm is degenerate; N may be singular.")
    a /= nrm
    return a, lambda_min

# Alias for backwards compatibility with RAGOLS notebook
generalized_optimal_polynomial2 = generalized_optimal_polynomial

def lanczos_optimal_polynomial(H, psi0, m, tol=1e-12):
    psi0 = np.asarray(psi0, dtype=complex).ravel()
    psi0 = psi0 / np.linalg.norm(psi0)
    n = H.shape[0]

    V = np.zeros((n, m), dtype=complex)
    alpha = np.zeros(m, dtype=float)
    beta = np.zeros(m-1, dtype=float)

    # --- Lanczos iteration ---
    V[:, 0] = psi0
    w = np.asarray(H @ V[:, 0]).ravel()
    alpha[0] = np.real(np.vdot(V[:, 0], w))

    m_actual = m  # will update if breakdown
    for j in range(m-1):
        w = w - alpha[j] * V[:, j]
        if j > 0:
            w = w - beta[j-1] * V[:, j-1]

        beta[j] = np.linalg.norm(w)
        if beta[j] < tol:
            m_actual = j + 1
            V = V[:, :m_actual]
            alpha = alpha[:m_actual]
            beta = beta[:j]
            break

        V[:, j+1] = w / beta[j]
        w = np.asarray(H @ V[:, j+1]).ravel()
        alpha[j+1] = np.real(np.vdot(V[:, j+1], w))

    # --- Ritz eigenproblem in T ---
    T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    eigvals, eigvecs = eigh(T)
    lambda_min = eigvals[0]
    y = eigvecs[:, 0]         # coefficients in Lanczos basis, length = m_actual

    # --- Moments and Gram matrix N (same as generalized) ---
    mu = np.empty(2*m_actual, dtype=complex)
    v = psi0.copy()
    mu[0] = np.vdot(psi0, v)
    for k in range(1, 2*m_actual):
        v = np.asarray(H @ v).ravel()
        mu[k] = np.vdot(psi0, v)
    mu = np.real_if_close(mu, tol=1000)

    N = np.fromfunction(lambda i, j: mu[i+j], (m_actual, m_actual), dtype=int)
    N = 0.5*(N + N.T)

    # --- Build orthonormal polynomials Q_j(x) matching v_j ---
    P = np.zeros((m_actual, m_actual), dtype=complex)
    P[0, 0] = 1.0  # Q_0(x) = 1

    for j in range(1, m_actual):
        # temp(x) = (x - alpha[j-1]) Q_{j-1}(x) - beta[j-2] Q_{j-2}(x)
        temp = np.zeros(m_actual, dtype=complex)
        # x * Q_{j-1}(x)
        temp[1:] = P[j-1, :-1]
        # - alpha_{j-1} Q_{j-1}(x)
        temp -= alpha[j-1] * P[j-1, :]
        # - beta_{j-2} Q_{j-2}(x) for j >= 2
        if j > 1:
            temp -= beta[j-2] * P[j-2, :]

        # divide by beta_{j-1} to match normalized Lanczos vectors
        temp /= beta[j-1]
        P[j, :] = temp

    # --- Combine with Ritz vector to get monomial coefficients ---
    # p(x) = sum_j y_j Q_j(x)
    a = np.zeros(m_actual, dtype=complex)
    for j in range(m_actual):
        a += y[j] * P[j, :]

    # --- N-normalize (same convention as generalized method) ---
    nrm = np.sqrt(np.real(a.conj().T @ (N @ a)))
    if not np.isfinite(nrm) or nrm < tol:
        raise np.linalg.LinAlgError("N-norm is degenerate; N may be singular.")
    a /= nrm

    return a, lambda_min

def apply_poly_to_state(a, H, psi):
    """
    Compute psi = p(H) psi0, where p(x) = sum_k a[k] x^k.
    Uses Horner's method (c * psi + H @ v) for sparse/dense matrix-free evaluation.
    a : array of polynomial coefficients (a[0] + a[1] x + ...).
    H : matrix (Hamiltonian, dense or sparse).
    psi : initial state vector.
    """
    psi_arr = np.asarray(psi, dtype=complex).ravel()
    result = a[-1] * psi_arr
    for c in reversed(a[:-1]):
        result = c * psi_arr + np.asarray(H @ result).ravel()
    norm = np.linalg.norm(result)
    if norm > 1e-15:
        result = result / norm
    return result

def make_polynomial_from_coef(a):
    # Create a polynomial function p(x) from coefficients a in ascending order.
    def p(x):
        return np.polyval(a[::-1], x)
    return p

def XXZ_problem(L, delta=1, boundary='open', init_type='HVA'):
    import networkx as nx
    from qrisp import QuantumVariable
    from qrisp.vqe import VQEProblem
    from qrisp.vqe.problems.heisenberg import create_heisenberg_init_function
    from qrisp.operators import X, Y, Z
    
    G = nx.Graph()
    if boundary == 'open':
        G.add_edges_from([(k,(k+1)%L) for k in range(L-1)]) 
    elif boundary == 'periodic':
        G.add_edges_from([(k,(k+1)%L) for k in range(L)])
    H = sum(X(i)*X(j)+Y(i)*Y(j)+delta*Z(i)*Z(j) for (i,j) in G.edges())
    
    
    def create_U0(G, init_type):

        if init_type=='Singlet':
            # Tensor product of singlet states
            M = nx.maximal_matching(G)
            U_singlet = create_heisenberg_init_function(M)
            return U_singlet

        if init_type=='HVA':
            # HVA warm start
            M = nx.maximal_matching(G)
            U_singlet = create_heisenberg_init_function(M)

            H0 = sum((X(i)*X(j)+Y(i)*Y(j)+Z(i)*Z(j)) for i,j in M)
            H1 = sum((X(i)*X(j)+Y(i)*Y(j)+Z(i)*Z(j)) for i,j in set(G.edges())-M)

            def ansatz(qv,theta):
                H1.trotterization(method='commuting')(qv, t=theta[1]/4)
                H0.trotterization(method='commuting')(qv, t=theta[0]/4)

            HVA = VQEProblem(H, ansatz, 2, init_function=U_singlet)
            U_HVA = HVA.train_function(QuantumVariable(G.number_of_nodes()), depth=1, max_iter=100)
            return U_HVA
    qv = QuantumVariable(L)
    U0 = create_U0(G, 'HVA')
    U0(qv)
    psi = qv.qs.statevector_array()
    return H.to_array(), psi

def run_param_rc(fontsize=24):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'axes.labelsize': fontsize,
        'axes.titlesize': fontsize,
        'font.size': fontsize,
        'savefig.dpi': 75,
        'lines.linewidth': 2.0,
        'lines.markersize': 8,
        'legend.fontsize': fontsize*0.9,
        'legend.labelspacing': .3,
        'legend.columnspacing': .3,
        'legend.handletextpad': .1,
        'text.usetex': False,                 # <- use mathtext, no LaTeX needed
        'mathtext.fontset': 'stix',
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    })

def run_GOLS(H, psi, lambda0, steps):
    """Run greedy OLS for a fixed number of steps, returning trajectories."""
    psi_current = np.asarray(psi, dtype=complex).ravel()
    psi_current = psi_current / np.linalg.norm(psi_current)
    energy_path = [expectation(H, psi_current)]
    fidelity_path = [fidelity(lambda0, psi_current)]
    states = [psi_current]
    a = np.array([1.0], dtype=complex)  # polynomial starts as identity
    log_scale = 0.0  # track scaling to avoid underflow
    for _ in range(steps):
        tau, psi_new, energy_curr = OLS_tau(H, psi_current)
        u = psi_current - tau * np.asarray(H @ psi_current).ravel()   # (I - tau H) |psi_k>
        n_k = np.linalg.norm(u)
        log_scale -= np.log(n_k)
        psi_current = psi_new # update state
        
        a_new = np.zeros(len(a) + 1, dtype=complex)
        a_new[:len(a)] = a
        a_new[1:] -= tau * a
        a = a_new
        energy_path.append(energy_curr)
        fidelity_path.append(fidelity(lambda0, psi_current))
        states.append(psi_current)
    scale = np.exp(log_scale)
    a_scaled = scale * a 
    return a_scaled, np.array(energy_path), np.array(fidelity_path), states

def krylov_optimal_path(H, psi, psi0, steps):
    """Krylov optimal energies/fidelities using degree-(k+1) polynomials."""
    energy_path = [expectation(H, psi)]
    fidelity_path = [fidelity(psi0, psi)]
    states = [psi]
    for k in range(1, steps + 1):
        poly_order = k + 1
        a_opt, _ = lanczos_optimal_polynomial(H, psi, poly_order)
        psi_opt = apply_poly_to_state(a_opt, H, psi)
        energy_path.append(expectation(H, psi_opt))
        fidelity_path.append(fidelity(psi0, psi_opt))
        states.append(psi_opt)
    return np.array(energy_path), np.array(fidelity_path), states

def computational_zero_state(L):
    """Return |0...0> for L qubits."""
    dim = 2 ** L
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    return psi

def ground_state(H):
    """
    Compute the ground state energy and state vector for a Hamiltonian H (dense or sparse).

    Parameters
    ----------
    H : array or sparse matrix
        Hamiltonian matrix.

    Returns
    -------
    E0 : float
        Ground state energy.
    psi0 : 1D complex ndarray
        Ground state eigenvector.
    """
    if sp_sparse.issparse(H):
        vals, vecs = eigsh(H, k=1, which='SA')
        return np.real(vals[0]), vecs[:, 0]
    else:
        vals, vecs = sp.linalg.eigh(H)
        return vals[0], vecs[:, 0]

def update_state_by_tau(H, psi, tau):
    """
    Apply (I - tau * H) to state psi and normalize.
    Works for both dense and sparse H without forming identity matrices.
    """
    psi_arr = np.asarray(psi, dtype=complex).ravel()
    new_state = psi_arr - tau * np.asarray(H @ psi_arr).ravel()
    norm = np.linalg.norm(new_state)
    if norm > 1e-15:
        new_state = new_state / norm
    return new_state

def update_state_by_tau_ls(H, psi, roots):
    """
    Apply (I - tau_i * H) for each root in roots to state psi and normalize at each step.
    Works for both dense and sparse H without forming identity matrices.
    """
    new_state = np.asarray(psi, dtype=complex).copy().ravel()
    for tau in roots:
        new_state = new_state - tau * np.asarray(H @ new_state).ravel()
        norm = np.linalg.norm(new_state)
        if norm > 1e-15:
            new_state /= norm
    return new_state
