import quimb as qu
import quimb.tensor as qtn
import numpy as np
from quimb.tensor import tensor_arbgeom as taga


def create_2d_hamiltonian_mpo(Lx:int, Ly:int, Jx:float, Jy:float, Jz:float):
    L = Lx * Ly
    coor_to_idx = lambda x, y: x * Ly + y
    idx_to_coor = lambda idx: (idx // Ly, idx % Ly)

    I = qu.pauli('I')
    X = qu.pauli('X')
    Y = qu.pauli('Y')
    Z = qu.pauli('Z')

    # now we define the MPO tensor
    d = Ly + 2
    Sf = d - 1

    H = qtn.MPO_zeros(L)

    for interaction_type, op, coupling_strength in zip(['X', 'Y', 'Z'], [X, Y, Z], [Jx, Jy, Jz]):

        W = np.zeros([d, d, 2, 2], dtype=complex)

        W[0, 0, :, :] = I
        W[0, 1, :, :] = op
        ## Absorb horizontal interaction
        W[1, Sf, :, :] = op

        ## Long-range Vertical interactions
        for y in range(1, Ly):
            W[y, y + 1, :, :] = I

        W[Ly, Sf, :, :] = op  # absorbing state for vertical interactions

        W[Sf, Sf, :, :] = I

        # define the end pieces
        Wl = W[0, :, :, :]
        Wr = W[:, Sf, :, :]

        W_edge = W.copy()
        W_edge[1, Sf, :, :] = 0 * op  # cancel consecutive edge between nodes on different rows

        # build the MPO
        tensor_list = []
        for x in range(Lx):
            for y in range(Ly):
                if x == 0 and y == 0:
                    tensor = Wl
                elif x == Lx - 1 and y == Ly - 1:
                    tensor = Wr
                elif (y == 0) and (Ly > 1):
                    tensor = W_edge
                else:
                    tensor = W
                tensor_list.append(tensor)

        H += coupling_strength * qtn.MatrixProductOperator(tensor_list)

    return H

def build_hamiltonian_mpo(n_sites:int):
    mpo = qtn.SpinHam1D(S=0.5, cyclic=None)
    mpo += 0.5, '+', '-'
    mpo += 0.5, '-', '+'
    mpo += 0.5, 'Z', 'Z'
    return mpo.build_mpo(n_sites)

def get_exact_energy(H):
    """
    Get the exact energy of the Hamiltonian via DMRG.
    """
    bond_dims = [16,32,128,512,1024]
    dmrg = qtn.DMRG2(H, bond_dims=bond_dims, cutoffs=1e-10)
    res = dmrg.solve(verbosity=0, max_sweeps=5)
    print("DMRG converged: ", res)
    return dmrg.energy, dmrg.state

def linear_ite_mpo(H, tau):
    return qtn.MPO_identity_like(H) - tau * H

def apply_operator(psi:qtn.MatrixProductState, A:qtn.MatrixProductOperator, max_bond:int):
    """
    Apply the linear operator to the state psi.
    """
    return qtn.tensor_1d_compress.mps_gate_with_mpo_dm(psi, A, max_bond=max_bond)

def get_energy(psi:qtn.MatrixProductState, hamiltonian:qtn.MatrixProductOperator, contract_tree=None):

    psi_ket = psi.copy()
    psi_bra = psi.H.reindex_sites(new_id="b{}", inplace=False)
    energy = (psi_bra | hamiltonian | psi_ket).contract(all, optimize=contract_tree)

    return energy

# def get_overlap(psi1:qtn.MatrixProductState, psi2:qtn.MatrixProductState, A:qtn.MatrixProductOperator, max_bond:int, contract_tree=None):
#     """
#     Compute the overlap <psi2|A|psi1>
#     """
#
#     if A is None:
#         overlap = (psi2.H | psi1).contract(all, max_bond=max_bond, optimize=contract_tree)
#     else:
#         psi2_bra = psi2.H.reindex_sites(new_id="b{}", inplace=False)
#         overlap = (psi2_bra| A | psi1).contract(all, max_bond=max_bond, optimize=contract_tree)
#
#     return overlap

def _mpo_matmul(A: qtn.MatrixProductOperator, B: qtn.MatrixProductOperator, *, compress=True, cutoff=1e-10, max_bond=None):
    """Return A @ B as an MPO (not a scalar)."""
    C = taga.tensor_network_apply_op_op(
        A, B,
        which_A='lower',   # contract A.lower with B.upper -> A @ B
        which_B='upper',
        contract=True,     # contract each site pair
        fuse_multibonds=True,
        compress=compress,
        cutoff=cutoff,
        max_bond=max_bond,
    )
    return C

def get_orders_of_H(H:qtn.MatrixProductOperator, max_deg:int, contract_tree=None):
    orders = []
    if max_deg == 0:
        orders.append(qtn.MPO_identity_like(H))
    elif max_deg == 1:
        orders.append(qtn.MPO_identity_like(H))
        orders.append(H)
    elif max_deg > 1:
        H_base = H.copy()

        orders.append(qtn.MPO_identity_like(H))
        orders.append(H.copy())

        for k in range(2, max_deg+1):
            H_to_k = _mpo_matmul(orders[k-1], H_base, max_bond=max_bond)
            orders.append(H_to_k)
    else:
        raise Exception("The maximal degree must be >= 0.")
    return orders


def get_krylov_components(psi:qtn.MatrixProductState, H:qtn.MatrixProductOperator, max_deg:int, orders_of_H:list=None, max_bond:int=None):
    ## Compute Krylov vectors
    vectors = []

    #psi.right_canonize()
    #norm = psi.norm().real
    #print(f"Norm of deg-{0} vector: {norm}")

    if orders_of_H is None:
        print("Compute Krylov vectors by iteratively applying the Hamiltonian.")
        vectors.append(psi)
        for k in range(1, max_deg+1):
            # Apply H to the state
            psi = apply_operator(psi, H, max_bond=max_bond)
            #psi.right_canonize()

            #norm = psi.norm().real
            #print(f"Norm of deg-{k} vector: {norm}")
            vectors.append(psi)

    else:
        print("Compute Krylov vectors with precomputed orders of the Hamiltonian")
        assert len(orders_of_H) == max_deg + 1
        for k in range(max_deg + 1):
            vec = apply_operator(psi, orders_of_H[k], max_bond=max_bond)
            #norm = vec.norm().real
            vectors.append(vec)

    return vectors

# def get_moment_matrices(krylov_components, H:qtn.MatrixProductOperator, contract_tree=None):
#     m = len(krylov_components)
#
#     H_mat, S_mat = np.zeros((m,m)), np.zeros((m,m))
#
#     for i in range(m):
#         for j in range(m):
#             print(i,j)
#             if i <= j:
#                 H_mat[i,j] = get_overlap(krylov_components[i], krylov_components[j], A=H, max_bond=max_bond, contract_tree=contract_tree).real
#                 S_mat[i,j] = get_overlap(krylov_components[i], krylov_components[j], A=None, max_bond=max_bond, contract_tree=contract_tree).real
#             else:
#                 H_mat[i,j] = H_mat[j,i]
#                 S_mat[i,j] = S_mat[j,i]
#
#     return H_mat, S_mat

def compute_moments(krylov_vectors: list[qtn.MatrixProductState], max_moment_deg: int):

    max_krylov_deg = len(krylov_vectors) - 1
    if max_moment_deg > 2*max_krylov_deg:
        raise Exception("The maximal moment degree must be <= 2*max_krylov_deg.")

    moments = [None for _ in range(max_moment_deg+1)]
    for moment_deg in range(max_moment_deg+1):
        # i = min(max_krylov_deg, moment_deg)
        # j = moment_deg - i
        # moments[moment_deg] = krylov_vectors[i].H @ krylov_vectors[j]

        close_values = []
        for i in range(0, min(max_krylov_deg, moment_deg)+1):
            j = moment_deg - i
            if j >= 0 and j <= max_krylov_deg:
                close_values.append((krylov_vectors[i].H @ krylov_vectors[j]).real)
        moments[moment_deg] = np.mean(close_values)



    return moments

def build_moment_matrices(krylov_vectors: list[qtn.MatrixProductState], max_deg: int):
    moments = compute_moments(krylov_vectors, max_moment_deg=2*max_deg+1)

    H_mat, S_mat = np.zeros((max_deg+1, max_deg+1)), np.zeros((max_deg+1, max_deg+1))

    for i in range(max_deg+1):
        for j in range(i, max_deg+1):
            H_mat[i, j] = H_mat[j, i] = moments[i+j+1]
            S_mat[i, j] = S_mat[j, i] = moments[i+j]

    return H_mat, S_mat

def compute_polynomial(H_mat, S_mat):
    eigvals, eigvecs = scipy.linalg.eigh(H_mat, S_mat)

    min_eigval = eigvals[0]
    min_eigvecs = eigvecs[:,0]
    return min_eigval, min_eigvecs

def generalized_eigh_pd(H, S, rtol=1e-10, atol=1e-12):
    # Hermitize to kill skew-symmetric/anti-Hermitian noise
    H = (H + H.conj().T) * 0.5
    S = (S + S.conj().T) * 0.5

    # Diagnose S
    s, U = scipy.linalg.eigh(S, check_finite=False)
    smax = np.max(np.abs(s))
    tau = max(atol, rtol * smax)
    keep = s > tau

    if not np.all(keep):
        dropped = np.count_nonzero(~keep)
        smin = s.min()
        print(f"[info] Filtering {dropped} near-null/negative S-modes; min eig(S)={smin:.3e}, tau={tau:.3e}")

    if np.any(s < -tau):
        print(f"[warn] S has significantly negative eigenvalues, e.g., {s[0]}; basis may be malformed or constraints inconsistent.")

    # Canonical orthogonalization
    X = U[:, keep] / np.sqrt(s[keep])  # broadcast over columns, shape (N, k)
    H_tilde = X.conj().T @ H @ X
    w, C = scipy.linalg.eigh(H_tilde, check_finite=False)
    V = X @ C  # generalized eigenvectors
    return w[0], V[:,0]

def prepare_MPO_poly_of_H(coeffs, orders):
    poly_of_H = None
    for c, op in zip(coeffs, orders):
        term = op.copy()
        if c != 1:
            term = c * term
        poly_of_H = term if poly_of_H is None else (poly_of_H + term)
        poly_of_H.compress(method='svd', max_bond=max_bond)
    return poly_of_H



if __name__ == '__main__':
    import scipy
    import pickle
    import cotengra as ctg
    np.random.seed(2002)

    opt = ctg.ReusableHyperOptimizer(methods=['greedy'], reconf_opts={}, max_repeats=32, max_time="rate:1e6", parallel=True)
    #opt = None

    max_bond = 1024

    deg_list = [1,2,3,4]
    total_deg = 30

    ## 1D case
    n_sites = 50
    init = 'hadamard' # 'dmrg' or 'hadamard'
    ols_filename = f'simulate_db_ite_n{n_sites}_{init}.pkl'
    poly_filename = f'simulate_poly_ite_n{n_sites}_{init}.pkl'
    H = build_hamiltonian_mpo(n_sites)

    ## 2D case
    # Lx, Ly = 3,3
    # Jx, Jy, Jz = 0.25, 0.25, 0.125
    # n_sites = Lx * Ly
    # init = 'hadamard' # 'dmrg' or 'hadamard'
    # ols_filename = f'simulate_db_ite_L{Lx}_{Ly}_{init}.pkl'
    # poly_filename = f'simulate_poly_ite_L{Lx}_{Ly}_{init}.pkl'
    # H = create_2d_hamiltonian_mpo(Lx, Ly, Jx, Jy, Jz)

    ## Rescale the Hamiltonian by its largest eigenvalue to prevent norm explosion.
    scaling_factor = -get_exact_energy(-H)[0]
    print(f"Max eigenvalue: {scaling_factor}")
    H = H / scaling_factor

    ## Loading the initial state
    try:
        with open(ols_filename, 'rb') as f:
            record = pickle.load(f)
            psi_init = record['psi_init']
            E_init = record['E_init']
            F_init = record['F_init']
            E_exact = record['E_exact']
            psi_exact = record['psi_exact']
            print(f"Initial energy {E_init:.2f}, initial fidelity {F_init:.2f}")
            print(f"Exact energy: {E_exact:.2f}")
            print("Greedy OLS stepwise energy:", np.round(record['optimal_time_energy'], 3))
    except FileNotFoundError:
        print("File not found")


    try:
        with open(poly_filename, 'rb') as f:
            record = pickle.load(f)

    except FileNotFoundError:
        record = {'n_sites': n_sites, 'E_exact': E_exact, 'psi_exact':psi_exact, 'scaling_factor': scaling_factor,
                  'psi_init': psi_init, 'E_init': E_init, 'F_init': F_init,
                  'deg_list': [], 'optimal_poly': [], 'energy': [], 'fidelity': []}


    print(f"Initial energy: {record['E_init']}")

    for deg in deg_list:
        if deg in record['deg_list']:
            continue

        num_rep = int(np.ceil(total_deg / deg))

        poly_list = []
        energy_list = []
        fidelity_list = []

        psi = psi_init.copy()
        print("Preparing orders of Hamiltonian...")
        orders_of_H = get_orders_of_H(H, max_deg=deg + 1, contract_tree=opt)

        for r in range(num_rep):
            print("Preparing Krylov vectors...")
            vectors = get_krylov_components(psi, H, max_deg=deg+1, orders_of_H=orders_of_H, max_bond=max_bond)
            print("Computing moment matrices...")

            H_mat, S_mat = build_moment_matrices(vectors, max_deg=deg)

            print("Solving eigenvalue...")
            #min_eigval, poly_coeffs = compute_polynomial(H_mat, S_mat)
            min_eigval, poly_coeffs = generalized_eigh_pd(H_mat, S_mat)
            energy = min_eigval * scaling_factor

            print(f"Polynomial for this iteration: {poly_coeffs}")
            print("Preparing polynomial p(H)...")
            poly_of_H = prepare_MPO_poly_of_H(poly_coeffs, orders_of_H[:len(poly_coeffs)])

            psi = apply_operator(psi, poly_of_H, max_bond=max_bond)
            psi.normalize()

            fidelity = abs(psi.H @ psi_exact)
            print(f"Degree {deg * (r + 1)}: Energy {energy}, Fidelity {fidelity}")

            poly_list.append(list(poly_coeffs))
            energy_list.append(energy)
            fidelity_list.append(fidelity)

        record['deg_list'].append(deg)
        record['optimal_poly'].append(poly_list)
        record['energy'].append(energy_list)
        record['fidelity'].append(fidelity_list)

        with open(poly_filename, 'wb') as f:
            pickle.dump(record, f)
        print('---------------')

    with open(poly_filename, 'wb') as f:
        pickle.dump(record, f)

