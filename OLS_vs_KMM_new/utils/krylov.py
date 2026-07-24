import pickle
from pathlib import Path

import numpy as np

from .lanczos_qrisp_08 import lanczos_expvals


def build_Hr_from_Tk(Tk: np.ndarray, D: int, r: int) -> np.ndarray:
    """Build H^{(r)}_{i,j} from Chebyshev moments Tk[m] = <T_m(H)>."""
    Tk = np.asarray(Tk)
    m_max_needed = 2 * D + r - 2
    if len(Tk) <= m_max_needed:
        raise ValueError(f"Need Tk up to index {m_max_needed}, but len(Tk)={len(Tk)}")

    H = np.empty((D, D), dtype=np.complex128)
    for i in range(D):
        for j in range(D):
            t1 = Tk[i + j + r]
            t2 = Tk[abs(i + j - r)]
            t3 = Tk[abs(i - j + r)]
            t4 = Tk[abs(i - j - r)]
            H[i, j] = 0.25 * (t1 + t2 + t3 + t4)
    return 0.5 * (H + H.conj().T)


def build_H_mats_up_to_r(Tk: np.ndarray, D: int, r_max: int = 0) -> dict[int, np.ndarray]:
    """Convenience wrapper returning {r: H^(r)} for r=0..r_max."""
    return {r: build_Hr_from_Tk(Tk, D, r) for r in range(r_max + 1)}


def get_tk_cache_path(tag, K, k_max, shots, cache_dir="tk_cache"):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"Tk_{tag}_K{K}_kmax{k_max}_shots{shots}.pkl"


def load_or_compute_tk(H, K, init_state, shots, k_max, tag="heisenberg", cache_dir="tk_cache"):
    path = get_tk_cache_path(tag, K, k_max, shots, cache_dir=cache_dir)
    if path.exists():
        print("Loading Tk from cache:", path)
        with path.open("rb") as f:
            return pickle.load(f)

    print("Computing Tk and saving to cache:", path)
    Tk_expvals = lanczos_expvals(H, K, init_state, mes_kwargs={"shots": shots}, k_max=k_max)
    with path.open("wb") as f:
        pickle.dump(Tk_expvals, f)
    return Tk_expvals
