"""Data loading with caching, mmap support, and alignment validation."""
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd

from .config import (
    ROOT, ART_META, ART_THUMBS, ART_FEATURE_SPECS, ART_STATS_COLUMNS_FILE, ART_IDS_FILE,
    MUSIC_META, MUSIC_THUMBS, MUSIC_FEATURE_SPECS, MUSIC_AUDIOSTATS_COLUMNS_FILE, MUSIC_IDS_FILE,
    FEATURES_DIR,
)

@lru_cache(maxsize=1)
def load_art_metadata() -> pd.DataFrame:
    df = pd.read_csv(ART_META)
    df["item_id"] = df["item_id"].astype(str)
    return df

@lru_cache(maxsize=1)
def load_music_metadata() -> pd.DataFrame:
    df = pd.read_csv(MUSIC_META)
    df["item_id"] = df["item_id"].astype(str)
    return df

def _load_ids(spec_file: str) -> np.ndarray:
    path = FEATURES_DIR / spec_file
    arr = np.load(path, mmap_mode="r")
    return arr.astype(str)

@lru_cache(maxsize=1)
def load_art_ids() -> np.ndarray:
    return _load_ids(ART_IDS_FILE)

@lru_cache(maxsize=1)
def load_music_ids() -> np.ndarray:
    return _load_ids(MUSIC_IDS_FILE)

def _load_feature_array(file_name: str, mmap: bool = True) -> np.ndarray:
    path = FEATURES_DIR / file_name
    if mmap:
        return np.load(path, mmap_mode="r")
    return np.load(path)

def _load_columns(file_name: str) -> List[str]:
    path = FEATURES_DIR / file_name
    return path.read_text(encoding="utf-8").strip().split()

@lru_cache(maxsize=1)
def load_art_features(mmap: bool = True) -> Dict[str, np.ndarray]:
    feats = {}
    for name, spec in ART_FEATURE_SPECS.items():
        feats[name] = _load_feature_array(spec["file"], mmap=mmap)
    return feats

@lru_cache(maxsize=1)
def load_music_features(mmap: bool = True) -> Dict[str, np.ndarray]:
    feats = {}
    for name, spec in MUSIC_FEATURE_SPECS.items():
        feats[name] = _load_feature_array(spec["file"], mmap=mmap)
    return feats

@lru_cache(maxsize=1)
def load_art_stats_columns() -> List[str]:
    return _load_columns(ART_STATS_COLUMNS_FILE)

@lru_cache(maxsize=1)
def load_music_audiostats_columns() -> List[str]:
    return _load_columns(MUSIC_AUDIOSTATS_COLUMNS_FILE)

def validate_alignment() -> Dict[str, bool]:
    """Verify that all feature arrays align with metadata row order."""
    results = {}

    art_meta = load_art_metadata()
    art_ids = load_art_ids()
    results["art_ids_match_metadata"] = (art_ids == art_meta["item_id"].to_numpy()).all()
    results["art_meta_len"] = len(art_meta)
    results["art_ids_len"] = len(art_ids)

    art_feats = load_art_features()
    for name, arr in art_feats.items():
        results[f"art_{name}_shape"] = arr.shape
        results[f"art_{name}_align"] = (arr.shape[0] == len(art_meta))

    music_meta = load_music_metadata()
    music_ids = load_music_ids()
    results["music_ids_match_metadata"] = (music_ids == music_meta["item_id"].to_numpy()).all()
    results["music_meta_len"] = len(music_meta)
    results["music_ids_len"] = len(music_ids)

    music_feats = load_music_features()
    for name, arr in music_feats.items():
        results[f"music_{name}_shape"] = arr.shape
        results[f"music_{name}_align"] = (arr.shape[0] == len(music_meta))

    return results

def get_thumb_path(item_id: str, modality: str) -> Path:
    """Resolve thumbnail path relative to project root."""
    if modality == "painting" or modality == "art":
        return ART_THUMBS / f"{item_id}.jpg"
    elif modality == "song" or modality == "music":
        return MUSIC_THUMBS / f"{item_id}.jpg"
    raise ValueError(f"Unknown modality: {modality}")

def get_audio_path(item_id: str, music_meta: pd.DataFrame) -> Optional[Path]:
    """Resolve audio file path relative to project root."""
    row = music_meta[music_meta["item_id"] == item_id]
    if row.empty:
        return None
    rel_path = row.iloc[0]["audio_path"]
    return ROOT / rel_path

def get_mel_path(item_id: str, music_meta: pd.DataFrame) -> Optional[Path]:
    """Resolve mel spectrogram path relative to project root."""
    row = music_meta[music_meta["item_id"] == item_id]
    if row.empty:
        return None
    rel_path = row.iloc[0]["mel_path"]
    return ROOT / rel_path

def load_thumb(item_id: str, modality: str):
    """Load thumbnail on demand."""
    from PIL import Image
    path = get_thumb_path(item_id, modality)
    if not path.exists():
        raise FileNotFoundError(f"Thumbnail not found: {path}")
    return Image.open(path)

def load_audio(item_id: str, music_meta: pd.DataFrame, seconds: float = 45.0, sr: int = 22050) -> np.ndarray:
    """Decode audio on demand via ffmpeg (matches prepare_dataset.py)."""
    import subprocess
    path = get_audio_path(item_id, music_meta)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Audio not found: {path}")
    cmd = [
        "ffmpeg", "-v", "error", "-t", str(seconds), "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)