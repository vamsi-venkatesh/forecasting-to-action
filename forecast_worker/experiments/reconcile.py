"""Linear forecast reconciliation for RQ2 (own small implementation; see PROTOCOL.md §12 for why not
hierarchicalforecast: its 1.5.3 install pulls qpsolvers, which is LGPL-3.0, outside the MIT/BSD/Apache rule).

Notation (Hyndman et al. 2011; Wickramasuriya, Athanasopoulos & Hyndman 2019): n nodes, m bottom series,
S (n x m) summing matrix, base forecasts yhat (n). A linear reconciliation is ytilde = S G yhat with
    G = (S' W^-1 S)^-1 S' W^-1.
  bottom_up    G = [0 | I_m]                         (only the bottom base forecasts are used)
  ols          W = I
  wls_struct   W = diag(S 1)                         (number of bottom series under each node)
  mint_shrink  W = lambda diag(Sigma) + (1 - lambda) Sigma, Sigma the error covariance, lambda the Schafer &
               Strimmer (2005) shrinkage intensity on the correlation scale, as Wickramasuriya et al. 2019 use:
               lambda = sum_{i != j} Var(r_ij) / sum_{i != j} r_ij^2, clipped to [0, 1].
Probabilistic reconciliation: every joint sample path (one draw of all n base values) is reconciled with the same
G (Panagiotelis et al. 2023, "Probabilistic forecast reconciliation", EJOR): the aggregate distribution is the
distribution of the SUM of the joint draws, never the sum of marginal quantiles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def summing_matrix(panel: pd.DataFrame, levels, node_ids: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
    """S over the harness's node ids (`level/label`, see harness.aggregate). Rows follow `node_ids`; columns are the
    bottom-level node ids (the last level) in sorted order."""
    bottom_name, bottom_cols = levels[-1]
    static = panel.drop_duplicates("unique_id")
    lab = lambda df, cols: (df[list(cols)].astype(str).agg("/".join, axis=1) if cols else pd.Series("total", index=df.index))
    bottom_ids = sorted((bottom_name + "/" + lab(static, bottom_cols)).unique())
    col = {b: j for j, b in enumerate(bottom_ids)}
    static = static.assign(_b=(bottom_name + "/" + lab(static, bottom_cols)).to_numpy())
    row = {n: i for i, n in enumerate(node_ids)}
    S = np.zeros((len(node_ids), len(bottom_ids)))
    for name, cols in levels:
        ids = name + "/" + lab(static, cols)
        for nid, b in zip(ids, static["_b"]):
            if nid in row:
                S[row[nid], col[b]] = 1.0
    if not (S.sum(axis=0) == len(levels)).all():
        raise SystemExit("summing matrix: a bottom series is missing from some level")
    return S, bottom_ids, node_ids


def shrink_covariance(E: np.ndarray, floor: float = 1e-9) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage of the sample covariance of errors E (samples x n) towards its diagonal.
    Returns (W, lambda). Zero-variance nodes get `floor` x mean variance on the diagonal so W is invertible."""
    E = np.asarray(E, dtype=float)
    T, n = E.shape
    X = E - E.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    var = sd ** 2
    good = sd > 0
    Z = np.zeros_like(X)
    Z[:, good] = X[:, good] / sd[good]
    R = Z.T @ Z / (T - 1)
    W_ = np.einsum("ti,tj->tij", Z, Z) if n <= 64 else None
    if W_ is not None:                     # exact formula (used by the tests on small n)
        var_r = T / (T - 1) ** 3 * ((W_ - W_.mean(axis=0)) ** 2).sum(axis=0)
    else:                                  # same quantity without the T x n x n tensor
        Z2 = Z ** 2
        s2 = Z2.T @ Z2                      # sum_t z_ti^2 z_tj^2
        wbar = Z.T @ Z / T
        var_r = T / (T - 1) ** 3 * (s2 - T * wbar ** 2)
    off = ~np.eye(n, dtype=bool)
    denom = (R[off] ** 2).sum()
    lam = float(np.clip(var_r[off].sum() / denom, 0.0, 1.0)) if denom > 0 else 1.0
    Sigma = X.T @ X / (T - 1)
    W = (1 - lam) * Sigma
    W[np.diag_indices(n)] = var
    fl = floor * (var[good].mean() if good.any() else 1.0)
    W[np.diag_indices(n)] = np.maximum(var, fl)
    return W, lam


def projection(S: np.ndarray, method: str, E1: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """G (m x n) for a method; E1 (samples x n) are the errors MinT's covariance is estimated from."""
    n, m = S.shape
    info = {}
    if method == "bottom_up":
        G = np.zeros((m, n))
        G[:, n - m:] = np.eye(m)
        if not np.allclose(S[n - m:], np.eye(m)):
            raise SystemExit("bottom_up expects the bottom nodes as the last m rows of S")
        return G, info
    if method == "ols":
        Winv = np.eye(n)
    elif method == "wls_struct":
        Winv = np.diag(1.0 / S.sum(axis=1))
    elif method == "mint_shrink":
        W, lam = shrink_covariance(E1)
        info["lambda"] = lam
        Winv = None
        L = np.linalg.cholesky(W)
        A = np.linalg.solve(L, S)               # L^-1 S
        B = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))   # W^-1 (n x n), via Cholesky
        G = np.linalg.solve(A.T @ A, S.T @ B)
        return G, info
    else:
        raise SystemExit(f"unknown reconciliation method {method}")
    StW = S.T @ Winv
    G = np.linalg.solve(StW @ S, StW)
    return G, info


def reconcile(S: np.ndarray, G: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """ytilde = S G y for one vector (n) or many (k x n)."""
    Y = np.asarray(Y, dtype=float)
    return (S @ (G @ Y.T)).T if Y.ndim == 2 else S @ (G @ Y)


def coherence_error(S: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """|node value - sum of its bottom-level values| for every node (0 on the bottom rows). Y: (n,) or (k, n)."""
    n, m = S.shape
    Y = np.asarray(Y, dtype=float)
    bottom = Y[..., n - m:]
    return np.abs(Y - bottom @ S.T)
