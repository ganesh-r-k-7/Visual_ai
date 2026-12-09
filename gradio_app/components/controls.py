"""Reusable control components for Gradio app."""
import gradio as gr
import pandas as pd
from typing import List, Optional, Dict, Any, Tuple

from app import (
    QUADRANT_ORDER, QUADRANT_LABELS,
    VALENCE_VALUES, AROUSAL_VALUES,
    DEFAULT_GRID_SIZE,
    get_available_styles, get_available_artists, get_available_emotions,
    get_feature_spaces, get_group_columns,
)
from gradio_app.config import (
    FEATURE_SPACE_DESCRIPTIONS,
    GRID_MODES,
    MODALITY_INFO,
    QUADRANT_COLORS,
)


def create_quadrant_filters(
    modality: str,
    quadrant_counts: Dict[str, int],
    elem_id_prefix: str = "",
) -> Tuple[gr.CheckboxGroup, Dict[str, int]]:
    """Create quadrant checkbox filters with counts."""
    choices = []
    for q in QUADRANT_ORDER:
        count = quadrant_counts.get(q, 0)
        label = QUADRANT_LABELS.get(q, q)
        color = QUADRANT_COLORS.get(q, '#95a5a6')
        # Use HTML for colored dot + label + count
        choices.append((f"{q} ({label}, {count})", q))
    
    checkbox_group = gr.CheckboxGroup(
        choices=[(f"{QUADRANT_LABELS[q]} ({quadrant_counts.get(q, 0)})", q) for q in QUADRANT_ORDER],
        label="Emotion Quadrants",
        value=QUADRANT_ORDER,  # All selected by default
        elem_id=f"{elem_id_prefix}_quadrants",
        elem_classes=["quadrant-filters"],
    )
    return checkbox_group, quadrant_counts


def create_valence_arousal_filters(
    modality: str,
    elem_id_prefix: str = "",
) -> Tuple[gr.CheckboxGroup, gr.CheckboxGroup]:
    """Create valence and arousal categorical filters."""
    valence_filter = gr.CheckboxGroup(
        choices=[(v, v) for v in VALENCE_VALUES],
        label="Valence",
        value=VALENCE_VALUES,
        elem_id=f"{elem_id_prefix}_valence",
    )
    
    arousal_filter = gr.CheckboxGroup(
        choices=[(a, a) for a in AROUSAL_VALUES],
        label="Arousal",
        value=AROUSAL_VALUES,
        elem_id=f"{elem_id_prefix}_arousal",
    )
    
    return valence_filter, arousal_filter


def create_style_filter(
    art_meta: pd.DataFrame,
    elem_id_prefix: str = "",
) -> gr.Dropdown:
    """Create style dropdown filter (art only)."""
    styles = get_available_styles(art_meta)
    return gr.Dropdown(
        choices=[("All Styles", "")] + [(s, s) for s in styles],
        label="Art Style",
        value="",
        multiselect=True,
        allow_custom_value=False,
        elem_id=f"{elem_id_prefix}_style",
        elem_classes=["searchable-dropdown"],
    )


def create_artist_filter(
    art_meta: pd.DataFrame,
    elem_id_prefix: str = "",
) -> gr.Dropdown:
    """Create artist dropdown filter (art only)."""
    artists = get_available_artists(art_meta)
    return gr.Dropdown(
        choices=[("All Artists", "")] + [(a, a) for a in artists],
        label="Artist",
        value="",
        multiselect=True,
        allow_custom_value=False,
        elem_id=f"{elem_id_prefix}_artist",
        elem_classes=["searchable-dropdown"],
    )


def create_emotion_filter(
    art_meta: pd.DataFrame,
    elem_id_prefix: str = "",
) -> gr.Dropdown:
    """Create dominant emotion dropdown filter (art only)."""
    emotions = get_available_emotions(art_meta)
    return gr.Dropdown(
        choices=[("All Emotions", "")] + [(e, e) for e in emotions],
        label="Dominant Emotion",
        value="",
        multiselect=True,
        allow_custom_value=False,
        elem_id=f"{elem_id_prefix}_emotion",
        elem_classes=["searchable-dropdown"],
    )


def create_continuous_sliders(
    music_meta: pd.DataFrame,
    elem_id_prefix: str = "",
) -> Tuple[gr.Slider, gr.Slider]:
    """Create continuous valence/arousal sliders (music only)."""
    v_min = float(music_meta['valence_mean'].min())
    v_max = float(music_meta['valence_mean'].max())
    a_min = float(music_meta['arousal_mean'].min())
    a_max = float(music_meta['arousal_mean'].max())
    
    valence_slider = gr.Slider(
        minimum=v_min,
        maximum=v_max,
        value=(v_min, v_max),
        step=0.1,
        label="Valence Mean Range",
        elem_id=f"{elem_id_prefix}_valence_range",
    )
    
    arousal_slider = gr.Slider(
        minimum=a_min,
        maximum=a_max,
        value=(a_min, a_max),
        step=0.1,
        label="Arousal Mean Range",
        elem_id=f"{elem_id_prefix}_arousal_range",
    )
    
    return valence_slider, arousal_slider


def create_grid_mode_controls(
    elem_id_prefix: str = "",
) -> Tuple[gr.Radio, gr.Slider, gr.Number]:
    """Create grid mode, size, and seed controls."""
    mode_radio = gr.Radio(
        choices=[(label, key) for key, label in GRID_MODES.items()],
        value="random",
        label="Grid Mode",
        elem_id=f"{elem_id_prefix}_grid_mode",
    )
    
    size_slider = gr.Slider(
        minimum=4,
        maximum=64,
        value=DEFAULT_GRID_SIZE,
        step=4,
        label="Grid Size",
        elem_id=f"{elem_id_prefix}_grid_size",
    )
    
    seed_input = gr.Number(
        value=None,
        label="Random Seed (optional)",
        precision=0,
        elem_id=f"{elem_id_prefix}_seed",
    )
    
    regenerate_btn = gr.Button(
        "Regenerate Grid",
        variant="primary",
        elem_id=f"{elem_id_prefix}_regenerate",
        elem_classes=["btn-primary"],
    )
    
    return mode_radio, size_slider, seed_input, regenerate_btn


def create_feature_space_selector(
    modality: str,
    elem_id_prefix: str = "",
) -> Tuple[gr.Dropdown, gr.Markdown]:
    """Create feature space selector with descriptions."""
    spaces = get_feature_spaces(modality)
    descriptions = FEATURE_SPACE_DESCRIPTIONS[modality]
    
    choices = [(descriptions[s]["label"], s) for s in spaces]
    
    dropdown = gr.Dropdown(
        choices=choices,
        value=spaces[0] if spaces else None,
        label="Feature Space",
        elem_id=f"{elem_id_prefix}_feature_space",
    )
    
    # Description markdown (updated via JS or event)
    default_desc = descriptions[spaces[0]]["description"] if spaces else ""
    desc_md = gr.Markdown(
        value=f"*{default_desc}*",
        elem_id=f"{elem_id_prefix}_feature_desc",
    )
    
    return dropdown, desc_md


def create_similarity_controls(
    modality: str,
    meta: pd.DataFrame,
    elem_id_prefix: str = "",
) -> Tuple[gr.Dropdown, gr.Dropdown, gr.Slider, gr.Checkbox, gr.Dropdown, gr.Number, gr.Button]:
    """Create controls for similarity grid tab."""
    # Seed item selector
    item_choices = _format_item_choices(meta)
    seed_dropdown = gr.Dropdown(
        choices=item_choices,
        label="Seed Item",
        value=item_choices[0][1] if item_choices else None,
        elem_id=f"{elem_id_prefix}_seed_item",
        allow_custom_value=False,
    )
    
    # Feature space
    spaces = get_feature_spaces(modality)
    descriptions = FEATURE_SPACE_DESCRIPTIONS[modality]
    feature_choices = [(descriptions[s]["label"], s) for s in spaces]
    feature_dropdown = gr.Dropdown(
        choices=feature_choices,
        value=spaces[0] if spaces else None,
        label="Feature Space",
        elem_id=f"{elem_id_prefix}_sim_feature_space",
    )
    
    # Grid size
    size_slider = gr.Slider(
        minimum=4,
        maximum=32,
        value=16,
        step=4,
        label="Number of Neighbors",
        elem_id=f"{elem_id_prefix}_sim_grid_size",
    )
    
    # Exclude same group
    exclude_checkbox = gr.Checkbox(
        label="Exclude same group (style/artist)",
        value=False,
        elem_id=f"{elem_id_prefix}_exclude_group",
        visible=(modality == "art"),
    )
    
    group_columns = get_group_columns(modality)
    group_dropdown = gr.Dropdown(
        choices=[(c.capitalize(), c) for c in group_columns],
        value=group_columns[0] if group_columns else None,
        label="Group By",
        elem_id=f"{elem_id_prefix}_group_column",
        visible=(modality == "art"),
    )
    
    # Seed
    seed_input = gr.Number(
        value=42,
        label="Random Seed",
        precision=0,
        elem_id=f"{elem_id_prefix}_sim_seed",
    )
    
    # Find similar button
    find_btn = gr.Button(
        "Find Similar",
        variant="primary",
        elem_id=f"{elem_id_prefix}_find_similar",
        elem_classes=["btn-primary"],
    )
    
    return (seed_dropdown, feature_dropdown, size_slider, 
            exclude_checkbox, group_dropdown, seed_input, find_btn)


def _format_item_choices(meta: pd.DataFrame) -> List[Tuple[str, str]]:
    """Format item choices for dropdown: 'item_id (quadrant, emotion)'."""
    choices = []
    for _, row in meta.iterrows():
        item_id = row['item_id']
        quadrant = row.get('quadrant', '')
        if modality_is_art(meta):
            emotion = row.get('dominant_emotion', '')
            label = f"{item_id} ({quadrant}, {emotion})"
        else:
            v_mean = row.get('valence_mean', 0)
            a_mean = row.get('arousal_mean', 0)
            label = f"{item_id} ({quadrant}, V:{v_mean:.1f} A:{a_mean:.1f})"
        choices.append((label, item_id))
    return choices


def modality_is_art(meta: pd.DataFrame) -> bool:
    """Check if metadata is for art modality."""
    return 'dominant_emotion' in meta.columns