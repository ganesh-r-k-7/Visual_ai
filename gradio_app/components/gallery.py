"""Gallery component for displaying image grids."""
import gradio as gr
from typing import List, Tuple, Optional
import pandas as pd

from app import QUADRANT_LABELS
from gradio_app.utils.image_utils import prepare_gallery_items, placeholder_image, THUMB_SIZE


def create_gallery(
    label: str = "Items",
    columns: int = 4,
    height: Optional[int] = None,
    elem_id: Optional[str] = None,
) -> gr.Gallery:
    """Create a Gradio Gallery component with consistent styling."""
    return gr.Gallery(
        label=label,
        columns=columns,
        height=height,
        elem_id=elem_id,
        show_label=True,
        container=True,
        object_fit="cover",
        allow_preview=True,
        preview=True,
        type="filepath",  # Use file paths for efficient loading
        fit_columns=True,
        elem_classes=["image-gallery"],
    )


def update_gallery(
    gallery: gr.Gallery,
    items_df: pd.DataFrame,
    modality: str,
) -> gr.Gallery:
    """
    Update gallery with new items.
    
    Args:
        gallery: Gradio Gallery component
        items_df: DataFrame with item metadata
        modality: 'art' or 'music'
    
    Returns:
        Updated gallery value (list of (path, caption) tuples)
    """
    if items_df is None or len(items_df) == 0:
        return []
    
    gallery_data = prepare_gallery_items(items_df, modality)
    return gallery_data


def create_empty_gallery_message(modality: str) -> str:
    """Create a message for empty gallery."""
    modality_name = "paintings" if modality == "art" else "music tracks"
    return f"No {modality_name} match the current filters. Try adjusting your selection."


def format_gallery_caption(row: pd.Series, modality: str) -> str:
    """Format a caption for a gallery item."""
    parts = [f"ID: {row['item_id']}"]
    
    if 'quadrant' in row and pd.notna(row['quadrant']):
        quadrant_label = QUADRANT_LABELS.get(row['quadrant'], row['quadrant'])
        parts.append(f"Quadrant: {quadrant_label}")
    
    if modality == "art":
        if 'valence' in row and pd.notna(row['valence']):
            parts.append(f"Valence: {row['valence']}")
        if 'arousal' in row and pd.notna(row['arousal']):
            parts.append(f"Arousal: {row['arousal']}")
        if 'dominant_emotion' in row and pd.notna(row['dominant_emotion']):
            parts.append(f"Emotion: {row['dominant_emotion']}")
    else:  # music
        if 'valence_mean' in row and pd.notna(row['valence_mean']):
            parts.append(f"Valence: {row['valence_mean']:.1f}")
        if 'arousal_mean' in row and pd.notna(row['arousal_mean']):
            parts.append(f"Arousal: {row['arousal_mean']:.1f}")
    
    return " | ".join(parts)