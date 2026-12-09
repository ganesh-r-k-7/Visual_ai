"""Metadata panel component for displaying item details."""
import gradio as gr
import pandas as pd
from typing import Optional, Dict, Any

from app import QUADRANT_LABELS, VALENCE_VALUES, AROUSAL_VALUES
from gradio_app.config import VALENCE_COLORS, AROUSAL_COLORS, QUADRANT_COLORS


def create_metadata_panel(
    label: str = "Item Details",
    elem_id: Optional[str] = None,
) -> gr.HTML:
    """Create an HTML component for the metadata panel."""
    return gr.HTML(
        value=_empty_panel_html(),
        label=label,
        elem_id=elem_id,
        elem_classes=["metadata-panel"],
    )


def _empty_panel_html() -> str:
    """HTML for empty metadata panel."""
    return '''
    <div class="metadata-panel">
        <h4>Item Details</h4>
        <div class="status-empty">Select an item from the gallery to view details</div>
    </div>
    '''


def update_metadata_panel(
    panel: gr.HTML,
    item_row: Optional[pd.Series],
    modality: str,
) -> str:
    """
    Update metadata panel with item details.
    
    Args:
        panel: Gradio HTML component
        item_row: DataFrame row with item metadata, or None
        modality: 'art' or 'music'
    
    Returns:
        HTML string for the panel
    """
    if item_row is None:
        return _empty_panel_html()
    
    if modality == "art":
        return _format_art_metadata(item_row)
    else:
        return _format_music_metadata(item_row)


def _format_art_metadata(row: pd.Series) -> str:
    """Format art item metadata as HTML."""
    item_id = row.get('item_id', 'Unknown')
    quadrant = row.get('quadrant', '')
    valence = row.get('valence', '')
    arousal = row.get('arousal', '')
    dominant_emotion = row.get('dominant_emotion', '')
    style = row.get('style', '')
    filename = row.get('filename', '')
    artist = _extract_artist(filename)
    description = row.get('description', '')
    emotional_impact = row.get('emotional_impact', '')
    healing_effects = row.get('healing_effects', '')
    brushstroke = row.get('brushstroke', '')
    color_text = row.get('color_text', '')
    composition = row.get('composition', '')
    light_and_shadow = row.get('light_and_shadow', '')
    line_quality = row.get('line_quality', '')
    
    quadrant_label = QUADRANT_LABELS.get(quadrant, quadrant)
    quadrant_color = QUADRANT_COLORS.get(quadrant, '#95a5a6')
    valence_color = VALENCE_COLORS.get(valence, '#95a5a6')
    arousal_color = AROUSAL_COLORS.get(arousal, '#95a5a6')
    
    html = f'''
    <div class="metadata-panel">
        <h4>🎨 Painting Details</h4>
        
        <div class="meta-row">
            <span class="meta-label">Item ID</span>
            <span class="meta-value">{item_id}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Artist</span>
            <span class="meta-value">{artist}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Style</span>
            <span class="meta-value">{style}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Quadrant</span>
            <span class="meta-value">
                <span style="background:{quadrant_color}; color:white; padding:0.15rem 0.5rem; border-radius:999px; font-size:0.7rem; font-weight:600;">
                    {quadrant_label}
                </span>
            </span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Valence</span>
            <span class="meta-value">
                <span class="badge badge-valence-{valence.lower()}">{valence}</span>
            </span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Arousal</span>
            <span class="meta-value">
                <span class="badge badge-arousal-{arousal.lower()}">{arousal}</span>
            </span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Dominant Emotion</span>
            <span class="meta-value">{dominant_emotion}</span>
        </div>
    '''
    
    if description:
        html += f'''
        <div class="meta-section">
            <div class="meta-section-title">Description</div>
            <div class="description-text">{_escape_html(description)}</div>
        </div>
        '''
    
    if emotional_impact:
        html += f'''
        <div class="meta-section">
            <div class="meta-section-title">Emotional Impact</div>
            <div class="description-text">{_escape_html(emotional_impact)}</div>
        </div>
        '''
    
    if healing_effects:
        html += f'''
        <div class="meta-section">
            <div class="meta-section-title">Healing Effects</div>
            <div class="description-text">{_escape_html(healing_effects)}</div>
        </div>
        '''
    
    # Visual attributes section
    attrs = []
    if brushstroke: attrs.append(("Brushstroke", brushstroke))
    if color_text: attrs.append(("Color", color_text))
    if composition: attrs.append(("Composition", composition))
    if light_and_shadow: attrs.append(("Light & Shadow", light_and_shadow))
    if line_quality: attrs.append(("Line Quality", line_quality))
    
    if attrs:
        html += '<div class="meta-section"><div class="meta-section-title">Visual Attributes</div>'
        for label, value in attrs:
            html += f'''
            <div class="meta-row">
                <span class="meta-label">{label}</span>
                <span class="meta-value">{_escape_html(value)}</span>
            </div>
            '''
        html += '</div>'
    
    html += '</div>'
    return html


def _format_music_metadata(row: pd.Series) -> str:
    """Format music item metadata as HTML."""
    item_id = row.get('item_id', 'Unknown')
    song_id = row.get('song_id', 'Unknown')
    quadrant = row.get('quadrant', '')
    valence = row.get('valence', '')
    arousal = row.get('arousal', '')
    valence_mean = row.get('valence_mean', 0)
    arousal_mean = row.get('arousal_mean', 0)
    valence_std = row.get('valence_std', 0)
    arousal_std = row.get('arousal_std', 0)
    valence_max_mean = row.get('valence_ max_mean', 0)  # Note: space in column name
    valence_max_std = row.get('valence_max_std', 0)
    valence_min_mean = row.get('valence_min_mean', 0)
    valence_min_std = row.get('valence_min_std', 0)
    arousal_max_mean = row.get('arousal_max_mean', 0)
    arousal_max_std = row.get('arousal_max_std', 0)
    arousal_min_mean = row.get('arousal_min_mean', 0)
    arousal_min_std = row.get('arousal_min_std', 0)
    
    quadrant_label = QUADRANT_LABELS.get(quadrant, quadrant)
    quadrant_color = QUADRANT_COLORS.get(quadrant, '#95a5a6')
    valence_color = VALENCE_COLORS.get(valence, '#95a5a6')
    arousal_color = AROUSAL_COLORS.get(arousal, '#95a5a6')
    
    html = f'''
    <div class="metadata-panel">
        <h4>🎵 Music Details</h4>
        
        <div class="meta-row">
            <span class="meta-label">Item ID</span>
            <span class="meta-value">{item_id}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Song ID</span>
            <span class="meta-value">{song_id}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Quadrant</span>
            <span class="meta-value">
                <span style="background:{quadrant_color}; color:white; padding:0.15rem 0.5rem; border-radius:999px; font-size:0.7rem; font-weight:600;">
                    {quadrant_label}
                </span>
            </span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Valence (categorical)</span>
            <span class="meta-value">
                <span class="badge badge-valence-{valence.lower()}">{valence}</span>
            </span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Arousal (categorical)</span>
            <span class="meta-value">
                <span class="badge badge-arousal-{arousal.lower()}">{arousal}</span>
            </span>
        </div>
    '''
    
    # Continuous scores section
    html += f'''
    <div class="meta-section">
        <div class="meta-section-title">Continuous DEAM Scores</div>
        <div class="meta-row">
            <span class="meta-label">Valence Mean ± Std</span>
            <span class="meta-value">{valence_mean:.2f} ± {valence_std:.2f}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Arousal Mean ± Std</span>
            <span class="meta-value">{arousal_mean:.2f} ± {arousal_std:.2f}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Valence Max Mean ± Std</span>
            <span class="meta-value">{valence_max_mean:.2f} ± {valence_max_std:.2f}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Valence Min Mean ± Std</span>
            <span class="meta-value">{valence_min_mean:.2f} ± {valence_min_std:.2f}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Arousal Max Mean ± Std</span>
            <span class="meta-value">{arousal_max_mean:.2f} ± {arousal_max_std:.2f}</span>
        </div>
        <div class="meta-row">
            <span class="meta-label">Arousal Min Mean ± Std</span>
            <span class="meta-value">{arousal_min_mean:.2f} ± {arousal_min_std:.2f}</span>
        </div>
    </div>
    '''
    
    html += '</div>'
    return html


def _extract_artist(filename: str) -> str:
    """Extract artist from filename: '0008111_IonAlinGheorghiu-Untitled.jpg' -> 'IonAlinGheorghiu'."""
    try:
        return filename.split("_", 1)[1].split("-")[0]
    except (IndexError, AttributeError):
        return "Unknown"


def _escape_html(text: str) -> str:
    """Escape HTML special characters."""
    if not isinstance(text, str):
        text = str(text)
    return (text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )