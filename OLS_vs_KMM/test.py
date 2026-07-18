import numpy as np
import pytest
from utils import (run_GOLS, 
                   generalized_optimal_polynomial,
                   lanczos_optimal_polynomial, 
                   apply_poly_to_state,
                   OLS_tau,
                   OLS_tau_from_moments,
                   OLS_energy_after_tau_from_moments,
                   update_cheb_coeffs_linear)


def test_ols_tau_from_moments_matches_direct_tau_and_minimizes_energy():
    """Check the stable tau expression against direct state update and numeric minimization."""
    H = np.diag([-0.8, 0.2, 0.9])
    psi = np.array([0.35, 0.55, 0.75], dtype=float)
    psi = psi / np.linalg.norm(psi)

    m1 = np.vdot(psi, H @ psi).real
    m2 = np.vdot(psi, H @ H @ psi).real
    m3 = np.vdot(psi, H @ H @ H @ psi).real

    tau_from_moments = OLS_tau_from_moments(m1, m2, m3)
    tau_direct, psi_new, E_direct = OLS_tau(H, psi)
    E_from_moments = OLS_energy_after_tau_from_moments(m1, m2, m3, tau_from_moments)

    assert np.isclose(tau_from_moments, tau_direct)
    assert np.isclose(E_from_moments, E_direct)
    assert np.isclose(E_direct, np.vdot(psi_new, H @ psi_new).real)

    tau_grid = np.linspace(tau_from_moments - 1.0, tau_from_moments + 1.0, 2001)
    energies = np.array([OLS_energy_after_tau_from_moments(m1, m2, m3, t) for t in tau_grid])
    assert E_from_moments <= energies.min() + 1e-6


def test_ols_tau_from_moments_handles_linear_stationary_equation():
    """When W=0, the stationary equation reduces to U*tau - V = 0."""
    m1 = 0.5
    m2 = 1.0
    m3 = 2.0
    U = m3 - m1 * m2
    V = m2 - m1**2
    W = m2**2 - m1 * m3
    assert np.isclose(W, 0.0)

    tau = OLS_tau_from_moments(m1, m2, m3)
    assert np.isclose(tau, V / U)

    h = 1e-6
    e_minus = OLS_energy_after_tau_from_moments(m1, m2, m3, tau - h)
    e_plus = OLS_energy_after_tau_from_moments(m1, m2, m3, tau + h)
    assert abs((e_plus - e_minus) / (2 * h)) < 1e-8


def test_update_cheb_coeffs_linear_preserves_fractional_coefficients():
    """Integer inputs must not truncate the 0.5*T2 term in (1 - x)^2."""
    coef = update_cheb_coeffs_linear([1, -1], 1)
    expected = np.array([1.5, -2.0, 0.5])

    assert coef.dtype.kind == "f"
    assert np.allclose(coef, expected)

    complex_coef = update_cheb_coeffs_linear(np.array([1 + 1j]), 0.5)
    assert complex_coef.dtype.kind == "c"
    assert np.allclose(complex_coef, np.array([1 + 1j, -0.5 - 0.5j]))

@pytest.mark.parametrize("n", [4, 8, 16, 32])
def test_ols(n, m=10):
    """Test that fidelity increases and polynomial energy matches."""
    np.random.seed(42)
    
    # Setup
    H = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    H = (H + H.conj().T) / 2
    psi = np.random.randn(n) + 1j * np.random.randn(n)
    psi = psi / np.linalg.norm(psi)
    
    vals, vecs = np.linalg.eigh(H)
    psi0 = vecs[:, 0] # Ground state
    
    # Run OLS
    a, E_ls, F_ls, states = run_GOLS(H, psi, psi0, m)
    
    # Test 1: Fidelity increases
    psi_poly = apply_poly_to_state(a, H, psi)
    F_init = F_ls[0]
    F_final = F_ls[-1]
    assert F_final >= F_init - 1e-10, f"Fidelity should increase: {F_init} -> {F_final}"
    
    # Test 2: Energy monotonically decreases
    assert all(E_ls[i] >= E_ls[i+1] - 1e-10 for i in range(len(E_ls)-1)), "Energy should decrease"
    
    # Test 3: Polynomial reproduces energy
    E_verify = np.real(np.vdot(psi_poly, H @ psi_poly))
    assert abs(E_ls[-1] - E_verify) < 1e-10, f"Energy mismatch: {E_ls[-1]} vs {E_verify}"

@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("m", [4, 8])
def test_generalized_optimal_polynomial(n, m):
    """Test generalized optimal polynomial method."""
    np.random.seed(42)
    
    # Setup
    H = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    H = (H + H.conj().T) / 2
    psi = np.random.randn(n) + 1j * np.random.randn(n)
    psi = psi / np.linalg.norm(psi)
    
    vals, vecs = np.linalg.eigh(H)
    lambda0, psi0 = vals[0], vecs[:, 0]
    
    # Run method
    a, E_min = generalized_optimal_polynomial(H, psi, m=m)
    
    # Test 1: Energy improves
    E_init = np.real(np.vdot(psi, H @ psi))
    assert E_min <= E_init + 1e-10, f"Energy should improve: {E_init} -> {E_min}"
    
    # Test 2: Polynomial reproduces energy
    psi_poly = apply_poly_to_state(a, H, psi)
    E_verify = np.real(np.vdot(psi_poly, H @ psi_poly))
    assert abs(E_min - E_verify) < 1e-8, f"Energy mismatch: {E_min} vs {E_verify}"
    
    # Test 3: Fidelity increases
    F_init = abs(np.vdot(psi0, psi)) ** 2
    F_final = abs(np.vdot(psi0, psi_poly)) ** 2
    assert F_final >= F_init - 1e-10, f"Fidelity should increase: {F_init} -> {F_final}"


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("m", [4, 8])
def test_lanczos_optimal_polynomial(n, m):
    """Test Lanczos optimal polynomial method."""
    np.random.seed(42)
    
    # Setup
    H = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    H = (H + H.conj().T) / 2
    psi = np.random.randn(n) + 1j * np.random.randn(n)
    psi = psi / np.linalg.norm(psi)
    
    vals, vecs = np.linalg.eigh(H)
    lambda0, psi0 = vals[0], vecs[:, 0]
    
    # Run method
    a, E_min = lanczos_optimal_polynomial(H, psi, m=m)
    
    # Test 1: Energy improves
    E_init = np.real(np.vdot(psi, H @ psi))
    assert E_min <= E_init + 1e-10, f"Energy should improve: {E_init} -> {E_min}"
    
    # Test 2: Polynomial reproduces energy
    psi_poly = apply_poly_to_state(a, H, psi)
    E_verify = np.real(np.vdot(psi_poly, H @ psi_poly))
    assert abs(E_min - E_verify) < 1e-8, f"Energy mismatch: {E_min} vs {E_verify}"
    
    # Test 3: Fidelity increases
    F_init = abs(np.vdot(psi0, psi)) ** 2
    F_final = abs(np.vdot(psi0, psi_poly)) ** 2
    assert F_final >= F_init - 1e-10, f"Fidelity should increase: {F_init} -> {F_final}"


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("m", [3, 4])
def test_methods_agree(n, m):
    """Test that both methods give same energy."""
    np.random.seed(42)
    
    H = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    H = (H + H.conj().T) / 2
    psi = np.random.randn(n) + 1j * np.random.randn(n)
    psi = psi / np.linalg.norm(psi)
    
    _, E_gen = generalized_optimal_polynomial(H, psi, m=m)
    _, E_lan = lanczos_optimal_polynomial(H, psi, m=m)
    
    assert abs(E_gen - E_lan) < 1e-8, f"Methods should agree: {E_gen} vs {E_lan}"
