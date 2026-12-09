"""Audio player component for music exploration."""
import gradio as gr
from typing import Optional, Tuple
import pandas as pd

from app import load_music_metadata
from gradio_app.utils.audio_utils import get_audio_path_str, format_audio_info


def create_audio_player(
    label: str = "Audio Preview",
    elem_id: Optional[str] = None,
) -> Tuple[gr.Audio, gr.Markdown]:
    """Create audio player with info display."""
    audio = gr.Audio(
        label=label,
        type="filepath",
        format="mp3",
        interactive=False,
        streaming=False,
        autoplay=False,
        elem_id=elem_id,
        elem_classes=["audio-player"],
        visible=False,  # Hidden until item selected
    )
    
    info_md = gr.Markdown(
        value="",
        elem_id=f"{elem_id}_info" if elem_id else None,
        visible=False,
    )
    
    return audio, info_md


def update_audio_player(
    audio: gr.Audio,
    info_md: gr.Markdown,
    item_id: Optional[str],
    music_meta: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[str], str, bool, bool]:
    """
    Update audio player for selected music item.
    
    Returns:
        Tuple of (audio_path, info_markdown, audio_visible, info_visible)
    """
    if item_id is None:
        return None, "", False, False
    
    if music_meta is None:
        music_meta = load_music_metadata()
    
    audio_path = get_audio_path_str(item_id, music_meta)
    info = format_audio_info(item_id, music_meta)
    
    if audio_path is None:
        return None, "*Audio file not available*", True, True
    
    # Format info markdown
    info_md_text = f"""
**Song ID:** {info.get('song_id', 'N/A')}  
**Quadrant:** {info.get('quadrant', 'N/A')}  
**Valence:** {info.get('valence', 'N/A')} ({info.get('valence_mean', 0):.2f} ± {info.get('valence_std', 0):.2f})  
**Arousal:** {info.get('arousal', 'N/A')} ({info.get('arousal_mean', 0):.2f} ± {info.get('arousal_std', 0):.2f})
"""
    
    return audio_path, info_md_text, True, True