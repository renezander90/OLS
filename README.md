## Tailoring polynomial filters for ground-state energy estimation guided by Riemannian geometry

https://arxiv.org/abs/2412.04554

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

## Authors 

Yudai Suzuki, René Zander, Andrew Wright, Li Xiaoyue, Thais L. Silva, Trong Duong, Oriel Kiss, Matic Petri\v{c}, Nelly H. Y. Ng, Marek Gluza