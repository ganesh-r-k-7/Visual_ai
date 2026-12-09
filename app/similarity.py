"""Cosine similarity and k-NN search utilities."""
from __future__ import annotations
import numpy as np
from typing import Optional, Tuple, List
from sklearn.metrics.pairwise import cosine_similarity


def l2_normalize(X: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of X."""
    norms = np.linalg.norm(X, axis=axis, keepdims=True)
    norms = np.maximum(norms, eps)
    return X / norms


def cosine_sim(X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
    """Cosine similarity between rows of X and Y (or X with itself)."""
    X = l2_normalize(X)
    if Y is None:
        return X @ X.T
    Y = l2_normalize(Y)
    return X @ Y.T


def knn_indices(
    query_vec: np.ndarray,
    corpus: np.ndarray,
    k: int,
    exclude_idx: Optional[int] = None,
    exclude_group: Optional[np.ndarray] = None,
    query_group: Optional[int] = None,
) -> np.ndarray:
    """
    Return indices of k nearest neighbors of query_vec in corpus (cosine similarity).

    Args:
        query_vec: (D,) or (1, D) query vector
        corpus: (N, D) corpus vectors
        k: number of neighbors to return
        exclude_idx: single index to exclude (e.g., the query itself)
        exclude_group: (N,) array of group IDs; neighbors with same group as query_group are excluded
        query_group: group ID of query; used with exclude_group

    Returns:
        (k,) array of neighbor indices, sorted by descending similarity
    """
    if query_vec.ndim == 1:
        query_vec = query_vec[None, :]

    sims = cosine_similarity(query_vec, corpus).ravel()

    # Build mask of allowed candidates
    allowed = np.ones(len(corpus), dtype=bool)
    if exclude_idx is not None:
        allowed[exclude_idx] = False
    if exclude_group is not None and query_group is not None:
        allowed &= (exclude_group != query_group)

    if not allowed.any():
        return np.array([], dtype=int)

    allowed_sims = np.where(allowed, sims, -np.inf)

    if k >= allowed.sum():
        k = int(allowed.sum())

    # argpartition for top-k, then sort those k
    topk_idx = np.argpartition(-allowed_sims, k)[:k]
    topk_idx = topk_idx[np.argsort(-allowed_sims[topk_idx])]
    return topk_idx


def knn_indices_batch(
    queries: np.ndarray,
    corpus: np.ndarray,
    k: int,
    exclude_self: bool = True,
    exclude_groups: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Batched k-NN search.

    Args:
        queries: (Q, D) query vectors
        corpus: (N, D) corpus vectors
        k: neighbors per query
        exclude_self: if True and queries share indices with corpus, exclude same index
        exclude_groups: (N,) group IDs for corpus; queries assumed to have same groups at same indices

    Returns:
        (Q, k) array of neighbor indices
    """
    Q, N = queries.shape[0], corpus.shape[0]
    sims = cosine_similarity(queries, corpus)  # (Q, N)

    allowed = np.ones((Q, N), dtype=bool)
    if exclude_self and Q == N:
        allowed[np.arange(Q), np.arange(Q)] = False
    if exclude_groups is not None:
        allowed &= (exclude_groups[None, :] != exclude_groups[:, None])

    # Replace disallowed with -inf
    sims = np.where(allowed, sims, -np.inf)

    # Top-k per row
    k_eff = min(k, int(allowed.sum(axis=1).min()))
    if k_eff <= 0:
        return np.full((Q, k), -1, dtype=int)

    topk = np.argpartition(-sims, k_eff, axis=1)[:, :k_eff]
    # Sort each row's top-k
    row_idx = np.arange(Q)[:, None]
    sorted_order = np.argsort(-sims[row_idx, topk], axis=1)
    topk_sorted = np.take_along_axis(topk, sorted_order, axis=1)

    # Pad if needed
    if k_eff < k:
        pad = np.full((Q, k - k_eff), -1, dtype=int)
        topk_sorted = np.hstack([topk_sorted, pad])

    return topk_sorted


def neighbour_agreement(
    X: np.ndarray,
    labels: np.ndarray,
    k: int = 10,
    exclude_groups: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Compute per-item neighbour agreement (fraction of k-NN sharing the same label).

    Args:
        X: (N, D) feature matrix
        labels: (N,) labels
        k: number of neighbors
        exclude_groups: (N,) optional group IDs to exclude from neighborhood

    Returns:
        per_item_agreement: (N,) fraction of k-NN with same label
        chance_baseline: expected agreement by chance
    """
    labels = np.asarray(labels)
    N = len(labels)
    sims = cosine_sim(X)
    allowed = ~np.eye(N, dtype=bool)
    if exclude_groups is not None:
        g = np.asarray(exclude_groups)
        allowed &= (g[:, None] != g[None, :])

    if allowed.sum(axis=1).min() < k:
        raise ValueError(f"Some items have fewer than {k} allowed neighbors")

    sims = np.where(allowed, sims, -np.inf)
    nn = np.argpartition(-sims, k, axis=1)[:, :k]
    same = labels[:, None] == labels[None, :]
    per_item = np.take_along_axis(same, nn, axis=1).mean(axis=1)
    baseline = ((same & allowed).sum(axis=1) / allowed.sum(axis=1)).mean()
    return per_item, baseline


def get_feature_matrix(
    features_dict: dict,
    feature_name: str,
    normalize: bool = True,
) -> np.ndarray:
    """Extract and optionally normalize a feature matrix from a features dict."""
    X = features_dict[feature_name]
    if normalize:
        X = l2_normalize(X)
    return X