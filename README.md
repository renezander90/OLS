## Tailoring polynomial filters for ground-state energy estimation guided by Riemannian geometry

## About

Constructing polynomial eigenvalue filters of Hamiltonians offers a versatile approach to quantum algorithm design with a wide range of applications to computational tasks. 
In this work, we propose a method for tailoring polynomial filters based on geodesic gradient descent, i.e., gradient descent on a Riemannian manifold, with a particular focus on ground-state energy estimation.
The key idea of our approach builds on a connection between geodesic gradient descent on the special unitary group and polynomial filter synthesis: the choice of step sizes in geodesic gradient descent determines the coefficients of the corresponding polynomial.
To exploit this connection, we derive analytical expressions for the one-step optimal line search (OLS) in geodesic gradient descent.
We then develop two strategies for polynomial filter synthesis based on these expressions.
The first is \textit{greedy OLS} (GOLS), which applies the OLS at each step.
The second is \textit{root-adapted greedy OLS} (RAGOLS), a heuristic that adaptively updates the roots of the filter polynomial using the OLS in pursuit of global optimality.
We numerically demonstrate that, in the presence of measurement shot noise, RAGOLS can outperform the Krylov subspace method at the same cost of quantum circuit executions.
Moreover, through matrix product state simulations of the XXZ model on an $8\times 8$ square lattice, we investigate the usefulness of OLS for larger system sizes.
These results highlight the potential of geodesic gradient descent as a foundation for constructing polynomial energy filters.

## Figures

| Figure | Paper Title | Notebook |
| --- | --- | --- |
| FIG. 1 | Energy distributions of three initial states in the eigenbasis of $H$. | [`OLS_vs_KMM/Fig1_energy_skewness.ipynb`](OLS_vs_KMM/Fig1_energy_skewness.ipynb) |
| FIG. 2 | Different optimal points for mean-energy minimization and fidelity maximization. | [`OLS_vs_KMM/Fig2_cost_landscape.ipynb`](OLS_vs_KMM/Fig2_cost_landscape.ipynb) |
| FIG. 3 | Performance comparison between GOLS and the Krylov subspace method. | [`OLS_vs_KMM/Fig3_GOLS_vs_Krylov_XXZ_sparse.ipynb`](OLS_vs_KMM/Fig3_GOLS_vs_Krylov_XXZ_sparse.ipynb) |
| FIG. 4 | Polynomial filters constructed by GOLS and the Krylov subspace method. | [`OLS_vs_KMM/Fig4_OLS_filter.ipynb`](OLS_vs_KMM/Fig4_OLS_filter.ipynb) |
| FIG. 5 | Root adaptation drives the GOLS polynomial toward the globally optimal Krylov polynomial. | [`OLS_vs_KMM/Fig5_ragols.ipynb`](OLS_vs_KMM/Fig5_ragols.ipynb) |
| FIG. 6 | Quantum circuits for estimating Hamiltonian moments using block encoding. | [`OLS_vs_KMM/Fig6_lanczos_resources_qrisp.ipynb`](OLS_vs_KMM/Fig6_lanczos_resources_qrisp.ipynb) |
| FIG. 7 | Energy comparison of GOLS, RAGOLS and the Krylov subspace method under shot noise. | [`OLS_vs_KMM/Fig7_shot_noise.ipynb`](OLS_vs_KMM/Fig7_shot_noise.ipynb) |
| FIG. 8 | Performance of GOLS for the XXZ model ($\Delta = 1/2$) in MPS simulations. | [`MPS/Fig8_db_test_excited.ipynb`](MPS/Fig8_db_test_excited.ipynb) |

> **Note:** Additional Figure 3 notebooks (`OLS_vs_KMM/Fig3_GOLS_vs_Krylov_XXZ.ipynb` and `OLS_vs_KMM/Fig3_GOLS_vs_Krylov_random.ipynb`) are also included in `OLS_vs_KMM/`, while `Fig3_GOLS_vs_Krylov_XXZ_sparse.ipynb` is the one used in the paper.

## Authors 

Yudai Suzuki, René Zander, Andrew Wright, Li Xiaoyue, Thais L. Silva, Trong Duong, Oriel Kiss, Matic Petri\v{c}, Nelly H. Y. Ng, Marek Gluza