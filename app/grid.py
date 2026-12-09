"""Grid generation: random, similarity-based, quadrant-based."""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple, Literal
from .similarity import knn_indices, get_feature_matrix
from .filters import filter_by_quadrant, balanced_sample_per_quadrant, get_quadrant_counts
from .config import QUADRANT_ORDER, DEFAULT_GRID_SIZE, DEFAULT_K
from .data_loader import load_art_features, load_music_features, load_art_metadata, load_music_metadata


FeatureSpace = Literal["colorhist", "stats", "clip", "mfcc", "audiostats", "cnn"]
Modality = Literal["art", "music"]


def _get_features_and_meta(modality: Modality) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    if modality == "art":
        return load_art_features(), load_art_metadata()
    else:
        return load_music_features(), load_music_metadata()


def _validate_feature_space(modality: Modality, feature_space: FeatureSpace) -> None:
    valid_art = {"colorhist", "stats", "clip"}
    valid_music = {"mfcc", "audiostats", "cnn"}
    valid = valid_art if modality == "art" else valid_music
    if feature_space not in valid:
        raise ValueError(f"Invalid feature space '{feature_space}' for {modality}. Valid: {valid}")


def random_grid(
    modality: Modality,
    n: int = DEFAULT_GRID_SIZE,
    quadrants: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Random grid of n items, optionally constrained to quadrants.
    """
    _, meta = _get_features_and_meta(modality)
    filtered = filter_by_quadrant(meta, quadrants)
    if len(filtered) == 0:
        return filtered
    rng = np.random.default_rng(seed)
    n = min(n, len(filtered))
    return filtered.sample(n=n, random_state=rng).reset_index(drop=True)


def quadrant_grid(
    modality: Modality,
    n_per_quadrant: int = 4,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Grid with n_per_quadrant items from each quadrant (balanced).
    Returns up to 4 * n_per_quadrant items.
    """
    _, meta = _get_features_and_meta(modality)
    return balanced_sample_per_quadrant(meta, n_per_quadrant, seed=seed)


def mixed_quadrant_grid(
    modality: Modality,
    n: int = DEFAULT_GRID_SIZE,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Grid with approximately equal representation from each available quadrant.
    """
    _, meta = _get_features_and_meta(modality)
    counts = get_quadrant_counts(meta)
    available_quads = [q for q, c in counts.items() if c > 0]
    if not available_quads:
        return meta.iloc[0:0].copy()

    n_per = max(1, n // len(available_quads))
    rng = np.random.default_rng(seed)
    parts = []
    for q in available_quads:
        subset = meta[meta["quadrant"] == q]
        take = min(n_per, len(subset))
        parts.append(subset.sample(n=take, random_state=rng))
    result = pd.concat(parts).sample(frac=1, random_state=rng).head(n)
    return result.reset_index(drop=True)


def similarity_grid(
    modality: Modality,
    seed_item_id: str,
    feature_space: FeatureSpace,
    n: int = DEFAULT_GRID_SIZE,
    k: int = DEFAULT_K,
    exclude_same_group: bool = False,
    group_column: Optional[str] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Grid of n items most similar to seed_item_id using cosine similarity in feature_space.

    Args:
        modality: "art" or "music"
        seed_item_id: item_id of the seed item
        feature_space: which feature space to use
        n: number of neighbors to return (excluding seed)
        k: internal k for k-NN search (should be >= n)
        exclude_same_group: if True, exclude items sharing group_column value with seed
        group_column: column name for grouping (e.g., "style", "artist")
        seed: random seed for tie-breaking

    Returns:
        DataFrame with n neighbor items, sorted by similarity (highest first)
    """
    _validate_feature_space(modality, feature_space)
    features, meta = _get_features_and_meta(modality)

    # Find seed index
    seed_idx = meta.index[meta["item_id"] == seed_item_id].tolist()
    if not seed_idx:
        raise ValueError(f"Seed item_id '{seed_item_id}' not found in {modality} metadata")
    seed_idx = seed_idx[0]

    X = get_feature_matrix(features, feature_space, normalize=True)
    query_vec = X[seed_idx]

    # Prepare exclusion group
    exclude_group = None
    query_group = None
    if exclude_same_group and group_column and group_column in meta.columns:
        exclude_group = meta[group_column].to_numpy()
        query_group = exclude_group[seed_idx]

    k_search = min(max(k, n), len(X) - 1)
    if k_search <= 0:
        return meta.iloc[0:0].copy()

    neighbor_indices = knn_indices(
        query_vec,
        X,
        k=k_search,
        exclude_idx=seed_idx,
        exclude_group=exclude_group,
        query_group=query_group,
    )

    # Take top n
    neighbor_indices = neighbor_indices[:n]
    if len(neighbor_indices) == 0:
        return meta.iloc[0:0].copy()

    result = meta.iloc[neighbor_indices].copy()
    result = result.reset_index(drop=True)
    return result


def similarity_grid_from_vector(
    modality: Modality,
    query_vector: np.ndarray,
    feature_space: FeatureSpace,
    n: int = DEFAULT_GRID_SIZE,
    k: int = DEFAULT_K,
    exclude_indices: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Similarity grid from an arbitrary query vector (not necessarily in the dataset).
    """
    _validate_feature_space(modality, feature_space)
    features, meta = _get_features_and_meta(modality)
    X = get_feature_matrix(features, feature_space, normalize=True)

    # Normalize query
    query_vec = query_vector.reshape(1, -1)
    query_vec = query_vec / np.maximum(np.linalg.norm(query_vec), 1e-12)

    exclude_idx = exclude_indices[0] if exclude_indices else None

    k_search = min(k, len(X))
    neighbor_indices = knn_indices(
        query_vec,
        X,
        k=k_search,
        exclude_idx=exclude_idx,
    )

    neighbor_indices = neighbor_indices[:n]
    if len(neighbor_indices) == 0:
        return meta.iloc[0:0].copy()

    result = meta.iloc[neighbor_indices].copy()
    return result.reset_index(drop=True)


def get_feature_spaces(modality: Modality) -> List[FeatureSpace]:
    """Return available feature spaces for a modality."""
    if modality == "art":
        return ["colorhist", "stats", "clip"]
    else:
        return ["mfcc", "audiostats", "cnn"]


def get_group_columns(modality: Modality) -> List[str]:
    """Return available grouping columns for exclusion."""
    if modality == "art":
        return ["style", "artist"]
    else:
        return []


def extract_artist(filename: str) -> str:
    """Extract artist from filename: '0008111_IonAlinGheorghiu-Untitled.jpg' -> 'IonAlinGheorghiu'."""
    try:
        return filename.split("_", 1)[1].split("-")[0]
    except IndexError:
        return filename


def add_artist_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'artist' column to art metadata."""
    if "filename" in df.columns:
        df = df.copy()
        df["artist"] = df["filename"].apply(extract_artist)
    return df