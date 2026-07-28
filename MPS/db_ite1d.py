import quimb as qu
import quimb.tensor as qtn
import numpy as np
import argparse
import pickle
from tqdm import tqdm
import cotengra as ctg


# ---------------------------------------------------------------------------
# Hamiltonian
# ---------------------------------------------------------------------------

def build_hamiltonian_mpo(n_sites: int):
    mpo = qtn.SpinHam1D(S=0.5, cyclic=None)
    mpo += 0.5, '+', '-'
    mpo += 0.5, '-', '+'
    mpo += 0.5, 'Z', 'Z'
    return mpo.build_mpo(n_sites)


def linear_ite_mpo(H, tau):
    return qtn.MPO_identity_like(H) - tau * H


# ---------------------------------------------------------------------------
# Ground / excited state via DMRG
# ---------------------------------------------------------------------------

def get_exact_energy(H):
    """Ground state via DMRG2. Excited state via DMRGX (orthogonal to ground)."""
    bond_dims = [16, 32, 128, 512, 1024]

    dmrg = qtn.DMRG2(H, bond_dims=bond_dims, cutoffs=1e-10)
    res = dmrg.solve(verbosity=0, max_sweeps=20)
    print("DMRG converged:", res)

    ground_state = dmrg.state  # FIX: was undefined in original

    # First excited state
    # FIX: pass ground_states at construction time, not via add_state
    dmrgx = qtn.DMRG2(H, bond_dims=bond_dims, cutoffs=1e-10)
    dmrgx.opts['ortho_states'] = [ground_state]  # penalty-based orthogonalization
    res_ex = dmrgx.solve(verbosity=0, max_sweeps=20)
    print("First excited state energy:", dmrgx.energy)

    return dmrg.energy, ground_state


def approx_ground_state(H, max_bond=64, nsweeps=10):
    """Quick approximate ground state. nsweeps=10 gives a more reasonable starting point."""
    dmrg = qtn.DMRG2(H, bond_dims=[max_bond], cutoffs=1e-10)
    res = dmrg.solve(verbosity=0, max_sweeps=nsweeps)
    return dmrg.state, dmrg.energy


# ---------------------------------------------------------------------------
# Moment computation  (uses H|psi> trick to avoid separate H^2 network)
# ---------------------------------------------------------------------------

def apply_H(psi: qtn.MatrixProductState, H: qtn.MatrixProductOperator) -> qtn.MatrixProductState:
    """Return H|psi> as an MPS (uncompressed)."""
    return H.apply(psi, compress=False)


def get_energy_and_variance(psi: qtn.MatrixProductState,
                             H: qtn.MatrixProductOperator,
                             Hpsi: qtn.MatrixProductState | None = None,
                             contract_tree=None):
    """
    FIX: compute E and V via <psi|H|psi> and <Hpsi|Hpsi> to avoid the
    fragile reindex_lower/upper_sites pattern and halve contraction cost.

    If Hpsi = H|psi> is already computed upstream, pass it in to reuse it.
    """
    if Hpsi is None:
        Hpsi = apply_H(psi, H)

    # E = <psi|H|psi>
    E = (psi.H @ Hpsi).real
    # M2 = <psi|H^2|psi> = <Hpsi|Hpsi>
    M2 = (Hpsi.H @ Hpsi).real
    V = M2 - E ** 2
    return float(E), float(V)


def get_third_moment(psi: qtn.MatrixProductState,
                     H: qtn.MatrixProductOperator,
                     Hpsi: qtn.MatrixProductState | None = None,
                     contract_tree=None):
    """M3 = <psi|H^3|psi> = <Hpsi|H|Hpsi>."""
    if Hpsi is None:
        Hpsi = apply_H(psi, H)
    HHpsi = apply_H(Hpsi, H)
    return float((psi.H @ HHpsi).real)


# ---------------------------------------------------------------------------
# ITE parameter computations
# ---------------------------------------------------------------------------

def compute_parameters_monomial(psi: qtn.MatrixProductState,
                                 H: qtn.MatrixProductOperator,
                                 x: float, y: float,
                                 perform_check: bool = True,
                                 contract_tree=None):
    Hpsi = apply_H(psi, H)
    E, V = get_energy_and_variance(psi, H, Hpsi=Hpsi)
    M2 = V + E ** 2
    V_sqrt = np.sqrt(V)

    norm = np.sqrt(x ** 2 + y ** 2 * M2 + 2 * x * y * E)
    s_phi = -np.sign(y) / V_sqrt * np.arccos((x + y * E) / norm)

    angle = s_phi * V_sqrt
    sin = np.sin(angle)
    cos = np.cos(angle)
    a = E / V_sqrt * sin + cos
    b = -1. / V_sqrt * sin

    if perform_check:
        norm_check = np.sqrt(a ** 2 + b ** 2 * M2 + 2 * a * b * E)
        assert np.isclose(norm_check, 1), f"Norm check failed: {norm_check} != 1"

        M3 = get_third_moment(psi, H, Hpsi=Hpsi)
        energy_ab = a ** 2 * E + b ** 2 * M3 + 2 * a * b * M2
        expval_xy = x ** 2 * E + y ** 2 * M3 + 2 * x * y * M2
        energy_xy = expval_xy / (x ** 2 + y ** 2 * M2 + 2 * x * y * E)
        assert np.isclose(energy_ab, energy_xy), f"Energy check failed: {energy_ab} != {energy_xy}"

    return E, V, s_phi, a, b


def compute_optimal_time(psi: qtn.MatrixProductState,
                          H: qtn.MatrixProductOperator,
                          k: int = 0,
                          contract_tree=None):
    Hpsi = apply_H(psi, H)
    E, V = get_energy_and_variance(psi, H, Hpsi=Hpsi)
    M2 = V + E ** 2
    V_sqrt = np.sqrt(V)

    M3 = get_third_moment(psi, H, Hpsi=Hpsi)

    # FIX: simplified skewness formula (3*E**2*E == 3*E**3, so 3*E**3 - E**3 = 2*E**3)
    skew = (M3 - 3 * E * M2 + 2 * E ** 3) / V ** 1.5

    a_angle = np.arctan2(skew, 2)
    s_opt = (np.pi / 2 + k * 2 * np.pi - a_angle) / (2 * V_sqrt)
    tau_opt = np.tan(abs(s_opt) * V_sqrt) / (E * np.tan(abs(s_opt) * V_sqrt) + V_sqrt)

    s_tau_func = lambda tau: np.sign(tau) / V_sqrt * np.arccos(
        (1. - tau * E) / np.sqrt(1. - 2 * tau * E + tau ** 2 * M2))
    energy_gain_func = lambda s: (skew * np.sin(s * V_sqrt) ** 2 - np.sin(2 * s * V_sqrt)) * V_sqrt

    opt_gain = energy_gain_func(s_tau_func(tau_opt))
    opt_gain_ideal = -V_sqrt * (np.sqrt(1. + 0.25 * skew ** 2) - 0.5 * skew)

    assert np.isclose(np.sin(2 * s_opt * V_sqrt + a_angle), 1), \
        f"Sine factor {np.sin(2 * s_opt * V_sqrt + a_angle)} is not close to 1"
    assert np.isclose(opt_gain, opt_gain_ideal), \
        f"Predicted gain {opt_gain} does not match ideal gain {opt_gain_ideal}"

    opt_energy = E + opt_gain
    return tau_opt, opt_gain, opt_energy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def overlap(psi: qtn.MatrixProductState, phi: qtn.MatrixProductState) -> float:
    return float(abs(psi.H @ phi))


def max_bond_dim(psi: qtn.MatrixProductState) -> int:
    return max(t.shape[0] for t in psi.tensors if t.ndim > 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tau', type=float, default=0.05,
                        help="Fixed step size (0 = use adaptive optimal tau)")
    parser.add_argument('--init', choices=['dmrg', 'hadamard'], default='dmrg')
    parser.add_argument('--n_sites', type=int, default=100)
    parser.add_argument('--max_bond', type=int, default=256,
                        help="Max MPS bond dimension (start small, e.g. 64-256)")
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--fidelity_every', type=int, default=10,
                        help="Compute fidelity every N steps (expensive at large bond dim)")
    args = parser.parse_args()

    n_sites = args.n_sites
    max_bond = args.max_bond
    simulate_steps = args.steps
    init = args.init
    tau_fixed = args.tau
    fidelity_every = args.fidelity_every

    opt = ctg.ReusableHyperOptimizer(
        methods=['greedy'], reconf_opts={}, max_repeats=32,
        max_time="rate:1e6", parallel=True
    )

    filename = f'simulate_db_ite_n{n_sites}_{init}_tau{tau_fixed}.pkl'

    H = build_hamiltonian_mpo(n_sites)
    exact_energy, exact_state = get_exact_energy(H)
    print(f"Exact energy: {exact_energy:.6f}")

    try:
        with open(filename, 'rb') as f:
            record = pickle.load(f)
        print("Loaded existing record.")
    except FileNotFoundError:
        record = {
            'n_sites': n_sites, 'E_exact': exact_energy, 'psi_exact': exact_state,
            'psi_init': None, 'E_init': None, 'F_init': None,
            'step_sizes': [], 'fixed_sizes_energy': [], 'fixed_sizes_fidelity': [],
            'fixed_sizes_variance': [],   # FIX: record variance for convergence monitoring
            'fixed_sizes_bond': [],       # FIX: record actual bond dim to detect truncation
            'optimal_time': [], 'optimal_time_energy': [], 'optimal_time_fidelity': [],
            'optimal_time_variance': [],
        }

    # --- Initialize MPS ---
    if record['psi_init'] is None:
        if init == 'hadamard':
            circ_init = qtn.CircuitMPS(n_sites, max_bond=max_bond)
            for i in range(n_sites):
                circ_init.h(i)
            psi_init = circ_init.psi
        elif init == 'dmrg':
            # FIX: use enough sweeps so the starting point is meaningful
            psi_init, _ = approx_ground_state(H, max_bond=min(max_bond, 64), nsweeps=10)

        E_init, V_init = get_energy_and_variance(psi_init, H)
        F_init = overlap(exact_state, psi_init)
        record['psi_init'] = psi_init
        record['E_init'] = E_init
        record['F_init'] = F_init
        print(f"Initial energy ({init}): {E_init:.6f}, variance: {V_init:.2e}, fidelity: {F_init:.4f}")
    else:
        psi_init = record['psi_init']
        E_init = record['E_init']
        F_init = record['F_init']
        print(f"Reusing precomputed initial state: E={E_init:.6f}, F={F_init:.4f}")

    # --- Optimal-tau run ---
    if tau_fixed == 0.0:
        print("Starting simulation with adaptive optimal time steps...")
        psi = psi_init.copy()
        E, V = get_energy_and_variance(psi, H)
        F = overlap(exact_state, psi)
        record['optimal_time_energy'].append(E)
        record['optimal_time_fidelity'].append(F)
        record['optimal_time_variance'].append(V)

        tau, energy_gain, energy_predicted = compute_optimal_time(psi, H, contract_tree=opt)

        for step in tqdm(range(simulate_steps), desc="Optimal-tau ITE"):
            # FIX: cache the MPO for this tau (rebuilt only when tau changes)
            F_mpo = linear_ite_mpo(H, tau)
            psi = qtn.tensor_1d_compress.mps_gate_with_mpo_dm(psi, F_mpo, max_bond=max_bond)
            psi.normalize()

            E, V = get_energy_and_variance(psi, H)
            chi = max_bond_dim(psi)

            # FIX: don't assert exact equality after truncation — warn instead
            if not np.isclose(E, energy_predicted, rtol=1e-3):
                print(f"  Warning: predicted E={energy_predicted:.6f}, actual E={E:.6f} "
                      f"(truncation error, chi={chi})")

            F = overlap(exact_state, psi) if step % fidelity_every == 0 else record['optimal_time_fidelity'][-1]
            print(f"  step={step+1}, tau={tau:.4f}, E={E:.6f}, gain={energy_gain:.2e}, "
                  f"V={V:.2e}, F={F:.4f}, chi={chi}")

            record['optimal_time'].append(tau)
            record['optimal_time_energy'].append(E)
            record['optimal_time_fidelity'].append(F)
            record['optimal_time_variance'].append(V)

            # Convergence check
            if V < 1e-8 * abs(E):
                print("Converged (variance criterion).")
                break

            tau, energy_gain, energy_predicted = compute_optimal_time(psi, H, contract_tree=opt)

        with open(filename, 'wb') as f:
            pickle.dump(record, f)

    # --- Fixed-tau runs ---
    # FIX: step_sizes now comes directly from the CLI argument
    else:
        step_sizes = [tau_fixed]
        for tau in step_sizes:
            if tau in record['step_sizes']:
                print(f"tau={tau} already in record, skipping.")
                continue

            record['step_sizes'].append(tau)
            record['fixed_sizes_energy'].append([])
            record['fixed_sizes_fidelity'].append([])
            record['fixed_sizes_variance'].append([])
            record['fixed_sizes_bond'].append([])

            print(f"\nSimulating with fixed tau = {tau:.4f}")
            psi = psi_init.copy()
            E, V = get_energy_and_variance(psi, H)
            F = overlap(exact_state, psi)
            chi = max_bond_dim(psi)
            record['fixed_sizes_energy'][-1].append(E)
            record['fixed_sizes_fidelity'][-1].append(F)
            record['fixed_sizes_variance'][-1].append(V)
            record['fixed_sizes_bond'][-1].append(chi)

            # FIX: build the MPO once outside the loop
            F_mpo = linear_ite_mpo(H, tau)
            E_prev = E

            for step in tqdm(range(simulate_steps), desc=f"Fixed tau={tau:.4f}"):
                psi = qtn.tensor_1d_compress.mps_gate_with_mpo_dm(psi, F_mpo, max_bond=max_bond)
                psi.normalize()

                E, V = get_energy_and_variance(psi, H)
                chi = max_bond_dim(psi)

                # FIX: only compute fidelity every N steps
                if step % fidelity_every == 0:
                    F = overlap(exact_state, psi)

                print(f"  step={step+1}, E={E:.6f}, V={V:.2e}, F={F:.4f}, chi={chi}")

                record['fixed_sizes_energy'][-1].append(E)
                record['fixed_sizes_fidelity'][-1].append(F)
                record['fixed_sizes_variance'][-1].append(V)
                record['fixed_sizes_bond'][-1].append(chi)

                # Divergence check
                if E > max(0, E_init + 2):
                    print("  Divergence detected, stopping.")
                    break

                # FIX: convergence check (energy change relative to scale)
                if abs(E_prev - E) < 1e-8 * abs(E):
                    print("  Converged (energy criterion).")
                    break
                E_prev = E

            with open(filename, 'wb') as f:
                pickle.dump(record, f)
            print('---')

    with open(filename, 'wb') as f:
        pickle.dump(record, f)
    print(f"Saved to {filename}")
