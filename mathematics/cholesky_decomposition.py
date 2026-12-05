
import numpy as np


def decompose_cholesky(matrix, jitter=1e-10):
    """Compute Cholesky lower-triangular factor with small diagonal jitter if needed."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Matrix must be square.")
    sym = 0.5 * (arr + arr.T)
    try:
        return np.linalg.cholesky(sym)
    except np.linalg.LinAlgError:
        n = sym.shape[0]
        return np.linalg.cholesky(sym + jitter * np.eye(n))