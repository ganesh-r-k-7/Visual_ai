"""Audio utilities for Gradio app - on-demand audio path resolution."""
from pathlib import Path
from typing import Optional

import pandas as pd
from app import get_audio_path, load_music_metadata, ROOT


def get_audio_path_for_item(item_id: str, music_meta: Optional[pd.DataFrame] = None) -> Optional[Path]:
    """
    Get the resolved audio file path for a music item.
    
    Args:
        item_id: Music item ID (e.g., 'mus_00002')
        music_meta: Optional pre-loaded music metadata DataFrame
    
    Returns:
        Resolved Path to audio file, or None if not found
    """
    if music_meta is None:
        music_meta = load_music_metadata()
    
    return get_audio_path(item_id, music_meta)


def check_audio_exists(item_id: str, music_meta: Optional[pd.DataFrame] = None) -> bool:
    """Check if audio file exists for a music item."""
    path = get_audio_path_for_item(item_id, music_meta)
    return path is not None and path.exists()


def get_audio_path_str(item_id: str, music_meta: Optional[pd.DataFrame] = None) -> Optional[str]:
    """
    Get audio file path as string for Gradio Audio component.
    Gradio Audio accepts file paths (type='filepath').
    """
    path = get_audio_path_for_item(item_id, music_meta)
    if path and path.exists():
        return str(path)
    return None


def format_audio_info(item_id: str, music_meta: Optional[pd.DataFrame] = None) -> dict:
    """Get formatted audio info for display."""
    if music_meta is None:
        music_meta = load_music_metadata()
    
    row = music_meta[music_meta['item_id'] == item_id]
    if row.empty:
        return {}
    
    row = row.iloc[0]
    return {
        'song_id': int(row.get('song_id', 0)),
        'valence_mean': float(row.get('valence_mean', 0)),
        'arousal_mean': float(row.get('arousal_mean', 0)),
        'valence_std': float(row.get('valence_std', 0)),
        'arousal_std': float(row.get('arousal_std', 0)),
        'quadrant': row.get('quadrant', ''),
        'valence': row.get('valence', ''),
        'arousal': row.get('arousal', ''),
    }