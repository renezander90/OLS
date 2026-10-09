import numpy as np
import quimb as qu
import quimb.tensor as qtn

def create_2d_hamiltonian_dense(Lx:int, Ly:int, Jx:float, Jy:float, Jz:float):
    L = Lx * Ly
    coor_to_idx = lambda x, y: x * Ly + y
    idx_to_coor = lambda idx: (idx // Ly, idx % Ly)

    I = qu.pauli('I')
    X = qu.pauli('X')
    Y = qu.pauli('Y')
    Z = qu.pauli('Z')

    H_dense = 0
    for i in range(L):
        x, y = idx_to_coor(i)
        if y < Ly - 1:  # horizontal interaction
            H_dense += Jx * qu.ikron([X, X], dims=[2] * L, inds=[i, i + 1])
            H_dense += Jy * qu.ikron([Y, Y], dims=[2] * L, inds=[i, i + 1])
            H_dense += Jz * qu.ikron([Z, Z], dims=[2] * L, inds=[i, i + 1])
            print("Adding horizontal interaction at coordinates:", (x, y), "and", idx_to_coor(i + 1))
        if x < Lx - 1:  # vertical interaction
            H_dense += Jx * qu.ikron([X, X], dims=[2] * L, inds=[i, i + Ly])
            H_dense += Jy * qu.ikron([Y, Y], dims=[2] * L, inds=[i, i + Ly])
            H_dense += Jz * qu.ikron([Z, Z], dims=[2] * L, inds=[i, i + Ly])
            print("Adding vertical interaction at coordinates:", (x, y), "and", idx_to_coor(i + Ly))

    return H_dense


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
        W_fsm = np.empty(shape=[d, d], dtype=object)

        W[0, 0, :, :] = I
        W_fsm[0, 0] = 'I'

        W[0, 1, :, :] = op
        W_fsm[0, 1] = interaction_type

        ## Absorb horizontal interaction
        W[1, Sf, :, :] = op
        W_fsm[1, Sf] = interaction_type

        ## Long-range Vertical interactions
        for y in range(1, Ly):
            W[y, y + 1, :, :] = I
            W_fsm[y, y + 1] = 'I'

        W[Ly, Sf, :, :] = op  # absorbing state for vertical interactions
        W_fsm[Ly, Sf] = interaction_type

        W[Sf, Sf, :, :] = I
        W_fsm[Sf, Sf] = 'I'

        # define the end pieces
        Wl = W[0, :, :, :]
        Wl_fsm = W_fsm[0, :]

        Wr = W[:, Sf, :, :]
        Wr_fsm = W_fsm[:, Sf]

        # print(W.shape)
        # print('--')
        # print(Wl_fsm)
        # print(W_fsm)
        # print(Wr_fsm)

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

if __name__ == "__main__":
    Lx = 2
    Ly = 3
    Jx = 1.0
    Jy = 1.0
    Jz = 2.0

    H_dense = create_2d_hamiltonian_dense(Lx, Ly, Jx, Jy, Jz)
    print("Dense Hamiltonian:")
    # print(H_dense)

    H = create_2d_hamiltonian_mpo(Lx, Ly, Jx, Jy, Jz)
    print("MPO Hamiltonian:")
    # print(H_mpo)

    print(np.allclose(H.to_dense(), H_dense))


