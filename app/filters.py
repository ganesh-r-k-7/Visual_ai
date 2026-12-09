"""Filtering utilities for metadata DataFrames."""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from .config import QUADRANT_ORDER, VALENCE_VALUES, AROUSAL_VALUES


def filter_by_quadrant(
    df: pd.DataFrame,
    quadrants: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter by emotion quadrant(s)."""
    if quadrants is None or len(quadrants) == 0:
        return df
    valid = [q for q in quadrants if q in QUADRANT_ORDER]
    if not valid:
        return df.iloc[0:0].copy()
    return df[df["quadrant"].isin(valid)].copy()


def filter_by_valence(
    df: pd.DataFrame,
    valence: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter by valence (Positive/Negative)."""
    if valence is None or len(valence) == 0:
        return df
    valid = [v for v in valence if v in VALENCE_VALUES]
    if not valid:
        return df.iloc[0:0].copy()
    return df[df["valence"].isin(valid)].copy()


def filter_by_arousal(
    df: pd.DataFrame,
    arousal: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter by arousal (High/Low)."""
    if arousal is None or len(arousal) == 0:
        return df
    valid = [a for a in arousal if a in AROUSAL_VALUES]
    if not valid:
        return df.iloc[0:0].copy()
    return df[df["arousal"].isin(valid)].copy()


def filter_by_dominant_emotion(
    df: pd.DataFrame,
    emotions: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter by dominant emotion (art only)."""
    if emotions is None or len(emotions) == 0:
        return df
    if "dominant_emotion" not in df.columns:
        return df
    return df[df["dominant_emotion"].isin(emotions)].copy()


def filter_by_style(
    df: pd.DataFrame,
    styles: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter by art style (art only)."""
    if styles is None or len(styles) == 0:
        return df
    if "style" not in df.columns:
        return df
    return df[df["style"].isin(styles)].copy()


def filter_by_artist(
    df: pd.DataFrame,
    artists: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter by artist name extracted from filename (art only)."""
    if artists is None or len(artists) == 0:
        return df
    if "filename" not in df.columns:
        return df
    # Artist is the part after first underscore, before hyphen: 0008111_IonAlinGheorghiu-Untitled.jpg
    artist_series = df["filename"].str.split("_", n=1).str[1].str.split("-", n=1).str[0]
    return df[artist_series.isin(artists)].copy()


def filter_by_continuous_valence_arousal(
    df: pd.DataFrame,
    valence_min: Optional[float] = None,
    valence_max: Optional[float] = None,
    arousal_min: Optional[float] = None,
    arousal_max: Optional[float] = None,
) -> pd.DataFrame:
    """Filter by continuous valence/arousal means (music only)."""
    if "valence_mean" not in df.columns or "arousal_mean" not in df.columns:
        return df
    mask = pd.Series(True, index=df.index)
    if valence_min is not None:
        mask &= df["valence_mean"] >= valence_min
    if valence_max is not None:
        mask &= df["valence_mean"] <= valence_max
    if arousal_min is not None:
        mask &= df["arousal_mean"] >= arousal_min
    if arousal_max is not None:
        mask &= df["arousal_mean"] <= arousal_max
    return df[mask].copy()


def filter_by_item_ids(
    df: pd.DataFrame,
    item_ids: List[str],
) -> pd.DataFrame:
    """Filter to specific item IDs, preserving input order."""
    if not item_ids:
        return df.iloc[0:0].copy()
    # Create categorical with the desired order for sorting
    id_series = pd.Series(item_ids, name="item_id")
    merged = id_series.to_frame().merge(df, on="item_id", how="left")
    return merged.reset_index(drop=True)


def get_quadrant_counts(df: pd.DataFrame) -> Dict[str, int]:
    """Return quadrant counts as dict with all quadrants represented."""
    counts = df["quadrant"].value_counts().to_dict()
    return {q: counts.get(q, 0) for q in QUADRANT_ORDER}


def get_available_styles(df: pd.DataFrame) -> List[str]:
    """Return sorted unique styles."""
    if "style" not in df.columns:
        return []
    return sorted(df["style"].dropna().unique().tolist())


def get_available_artists(df: pd.DataFrame) -> List[str]:
    """Return sorted unique artists extracted from filenames."""
    if "filename" not in df.columns:
        return []
    artists = df["filename"].str.split("_", n=1).str[1].str.split("-", n=1).str[0]
    return sorted(artists.dropna().unique().tolist())


def get_available_emotions(df: pd.DataFrame) -> List[str]:
    """Return sorted unique dominant emotions."""
    if "dominant_emotion" not in df.columns:
        return []
    return sorted(df["dominant_emotion"].dropna().unique().tolist())


def apply_filters(
    df: pd.DataFrame,
    quadrants: Optional[List[str]] = None,
    valence: Optional[List[str]] = None,
    arousal: Optional[List[str]] = None,
    emotions: Optional[List[str]] = None,
    styles: Optional[List[str]] = None,
    artists: Optional[List[str]] = None,
    valence_range: Optional[Tuple[float, float]] = None,
    arousal_range: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Apply multiple filters in sequence."""
    result = df
    result = filter_by_quadrant(result, quadrants)
    result = filter_by_valence(result, valence)
    result = filter_by_arousal(result, arousal)
    result = filter_by_dominant_emotion(result, emotions)
    result = filter_by_style(result, styles)
    result = filter_by_artist(result, artists)
    if valence_range:
        result = filter_by_continuous_valence_arousal(
            result, valence_min=valence_range[0], valence_max=valence_range[1]
        )
    if arousal_range:
        result = filter_by_continuous_valence_arousal(
            result, arousal_min=arousal_range[0], arousal_max=arousal_range[1]
        )
    return result


def balanced_sample_per_quadrant(
    df: pd.DataFrame,
    n_per_quadrant: int,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Sample up to n_per_quadrant items from each quadrant."""
    rng = np.random.default_rng(seed)
    parts = []
    for q in QUADRANT_ORDER:
        subset = df[df["quadrant"] == q]
        if len(subset) == 0:
            continue
        n = min(n_per_quadrant, len(subset))
        parts.append(subset.sample(n=n, random_state=rng))
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)