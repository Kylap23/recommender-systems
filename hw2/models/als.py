"""Implicit ALS and fixed-item Content ALS (seminar 7)."""
import numpy as np
from sklearn.preprocessing import normalize


def solve_profile(fixed, ids, alpha=20., reg=.1, weights=None, base=None):
    """c=1+alpha*r, p=1 on likes, zero otherwise; solve the normal equation."""
    if not len(ids):
        return np.zeros(fixed.shape[1], dtype=fixed.dtype)
    q = fixed[ids]
    c = alpha * (np.ones(len(ids)) if weights is None else weights)
    if base is None:
        base = fixed.T @ fixed + reg * np.eye(fixed.shape[1])
    return np.linalg.solve(base + q.T @ (q*c[:, None]), q.T @ (1+c))


def update(matrix, fixed, alpha, reg):
    base = fixed.T @ fixed + reg*np.eye(fixed.shape[1])
    out = np.zeros((matrix.shape[0], fixed.shape[1]), dtype=np.float64)
    for i in range(matrix.shape[0]):
        a,b = matrix.indptr[i:i+2]
        out[i] = solve_profile(fixed, matrix.indices[a:b], alpha, reg,
                               matrix.data[a:b], base)
    return out


def implicit_als(matrix, factors=32, iterations=5, alpha=20., reg=.1, seed=42):
    rng = np.random.default_rng(seed)
    items = rng.normal(0,.1,(matrix.shape[1],factors))
    transposed = matrix.T.tocsr()
    for _ in range(iterations):
        users = update(matrix, items, alpha, reg)
        items = update(transposed, users, alpha, reg)
    return normalize(items)


class ContentALS:
    """Fixed article embeddings; fit only a user vector from the permitted history."""
    def __init__(self, embeddings, alpha=20., reg=.1):
        self.items = np.asarray(embeddings, dtype=np.float64)
        self.alpha, self.reg = alpha, reg
        self.base = self.items.T @ self.items + reg*np.eye(self.items.shape[1])

    def score(self, anchors, candidates):
        x = solve_profile(self.items, np.asarray(anchors,dtype=int), self.alpha,
                          self.reg, base=self.base)
        return self.items[np.asarray(candidates,dtype=int)] @ x
