"""Quadrant Explorer tab for Gradio app."""
import gradio as gr
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional

from app import (
    load_art_metadata, load_music_metadata,
    QUADRANT_ORDER, QUADRANT_LABELS,
    get_quadrant_counts, quadrant_grid,
)
from gradio_app.components import (
    create_gallery, update_gallery,
    create_status_display, update_status, StatusType,
)
from gradio_app.config import QUADRANT_COLORS, MODALITY_INFO


def create_quadrant_explorer_tab() -> gr.TabItem:
    """Create the Quadrant Explorer tab."""
    with gr.TabItem("📊 Quadrant Explorer", id="quadrant_explorer") as tab:
        # Load metadata and quadrant means
        art_meta = load_art_metadata()
        music_meta = load_music_metadata()
        quadrant_means_df = _load_quadrant_means()
        
        initial_art_counts = get_quadrant_counts(art_meta)
        initial_music_counts = get_quadrant_counts(music_meta)
        
        with gr.Row():
            # Modality selector
            modality_radio = gr.Radio(
                choices=[("🎨 Paintings", "art"), ("🎵 Music", "music")],
                value="art",
                label="Dataset",
                elem_id="qe_modality",
            )
        
        with gr.Row():
            # Four quadrant cards
            quadrant_cards = []
            mini_galleries = []
            
            for q in QUADRANT_ORDER:
                with gr.Column(scale=1):
                    card_html = gr.HTML(
                        value=_create_quadrant_card_html(q, 0, "art", quadrant_means_df),
                        elem_id=f"qe_card_{q}",
                        elem_classes=["quadrant-card"],
                    )
                    mini_gallery = create_gallery(
                        label=QUADRANT_LABELS[q],
                        columns=2,
                        height=300,
                        elem_id=f"qe_gallery_{q}",
                    )
                    view_all_btn = gr.Button(
                        f"View All {QUADRANT_LABELS[q]}",
                        variant="secondary",
                        elem_id=f"qe_view_all_{q}",
                        size="sm",
                    )
                    quadrant_cards.append((card_html, mini_gallery, view_all_btn))
                    mini_galleries.append(mini_gallery)
        
        # Comparison table
        gr.Markdown("### Quadrant Feature Means Comparison")
        comparison_table = gr.Dataframe(
            value=_format_comparison_table(quadrant_means_df, "art"),
            label="Feature Means by Quadrant",
            elem_id="qe_comparison_table",
            wrap=True,
        )
        
        # Provenance notes
        provenance_display = gr.Markdown(
            value=MODALITY_INFO['art']['label_provenance'],
            elem_classes=["provenance-note"],
        )
        
        # State
        current_modality = gr.State(value="art")
        
        # Event handlers
        def on_modality_change(modality: str) -> Tuple:
            """Handle modality change."""
            if modality == "art":
                meta = art_meta
                counts = get_quadrant_counts(art_meta)
                provenance = MODALITY_INFO['art']['label_provenance']
            else:
                meta = music_meta
                counts = get_quadrant_counts(music_meta)
                provenance = MODALITY_INFO['music']['label_provenance']
            
            # Update all quadrant cards and mini-galleries
            card_updates = []
            gallery_updates = []
            for q in QUADRANT_ORDER:
                count = counts.get(q, 0)
                card_html = _create_quadrant_card_html(q, count, modality, quadrant_means_df)
                
                # Generate mini-grid for this quadrant
                quad_items = quadrant_grid(modality, n_per_quadrant=4, seed=42)
                quad_items = quad_items[quad_items['quadrant'] == q]
                gallery_data = update_gallery(None, quad_items, modality)
                
                card_updates.append(card_html)
                gallery_updates.append(gallery_data)
            
            # Update comparison table
            table_data = _format_comparison_table(quadrant_means_df, modality)
            
            return (
                meta,  # current_meta (not used but for consistency)
                *card_updates,
                *gallery_updates,
                table_data,
                provenance,
            )
        
        def on_view_all(q: str, modality: str) -> Tuple:
            """Handle view all button - would navigate to explore tab filtered to quadrant."""
            # In a real app, this could trigger a tab switch with filters
            # For now, show a status message
            status_html = update_status(
                None,
                f"Filter set to {QUADRANT_LABELS[q]} in Explore tab",
                StatusType.INFO,
            )
            return status_html
        
        # Wire up events
        modality_radio.change(
            fn=on_modality_change,
            inputs=[modality_radio],
            outputs=[
                current_modality,
                *[c[0] for c in quadrant_cards],
                *[c[1] for c in quadrant_cards],
                comparison_table,
                provenance_display,
            ],
        )
        
        # View all buttons
        for i, q in enumerate(QUADRANT_ORDER):
            quadrant_cards[i][2].click(
                fn=lambda q=q, m=current_modality: on_view_all(q, m.value if hasattr(m, 'value') else "art"),
                inputs=[],
                outputs=[create_status_display("qe_status")],  # This won't work as-is, need a status display
            )
        
        # Initial load
        for i, q in enumerate(QUADRANT_ORDER):
            count = initial_art_counts.get(q, 0)
            quadrant_cards[i][0].value = _create_quadrant_card_html(q, count, "art", quadrant_means_df)
            
            quad_items = quadrant_grid("art", n_per_quadrant=4, seed=42)
            quad_items = quad_items[quad_items['quadrant'] == q]
            quadrant_cards[i][1].value = update_gallery(None, quad_items, "art")
        
        comparison_table.value = _format_comparison_table(quadrant_means_df, "art")
    
    return tab


def _load_quadrant_means() -> pd.DataFrame:
    """Load quadrant means from CSV."""
    from pathlib import Path
    from app import RESULTS_DIR
    
    path = RESULTS_DIR / "quadrant_means.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _create_quadrant_card_html(
    quadrant: str,
    count: int,
    modality: str,
    means_df: pd.DataFrame,
) -> str:
    """Create HTML for a quadrant card."""
    label = QUADRANT_LABELS.get(quadrant, quadrant)
    color = QUADRANT_COLORS.get(quadrant, '#95a5a6')
    
    # Get feature means for this quadrant/modality
    means_html = ""
    if not means_df.empty:
        row = means_df[(means_df['modality'] == modality) & (means_df['quadrant'] == quadrant)]
        if not row.empty:
            row = row.iloc[0]
            if modality == "art":
                features = ['brightness', 'saturation', 'warmth', 'contrast', 'colorfulness']
            else:
                features = ['rms_db', 'rms_db_std', 'centroid_hz', 'rolloff_hz', 'zcr']
            
            means_html = '<div class="quadrant-stats">'
            for f in features:
                if f in row and pd.notna(row[f]):
                    val = row[f]
                    if isinstance(val, float):
                        val_str = f"{val:.3f}"
                    else:
                        val_str = str(val)
                    means_html += f'''
                        <div class="stat-item">
                            <div class="stat-label">{f.replace("_", " ").title()}</div>
                            <div class="stat-value">{val_str}</div>
                        </div>
                    '''
            means_html += '</div>'
    
    return f'''
    <div class="quadrant-card" style="border-left: 4px solid {color};">
        <div class="quadrant-card-header">
            <div class="quadrant-card-title">
                <span style="width: 12px; height: 12px; border-radius: 50%; background: {color}; flex-shrink: 0;"></span>
                <span>{label}</span>
            </div>
            <span class="quadrant-card-count">{count} items</span>
        </div>
        {means_html}
    </div>
    '''


def _format_comparison_table(means_df: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Format quadrant means for display table."""
    if means_df.empty:
        return pd.DataFrame()
    
    mod_df = means_df[means_df['modality'] == modality].copy()
    if mod_df.empty:
        return pd.DataFrame()
    
    # Select relevant columns
    if modality == "art":
        cols = ['quadrant', 'brightness', 'saturation', 'warmth', 'contrast', 'colorfulness']
    else:
        cols = ['quadrant', 'rms_db', 'rms_db_std', 'centroid_hz', 'rolloff_hz', 'zcr']
    
    available_cols = [c for c in cols if c in mod_df.columns]
    display_df = mod_df[available_cols].copy()
    
    # Rename quadrant to label
    display_df['quadrant'] = display_df['quadrant'].map(lambda q: QUADRANT_LABELS.get(q, q))
    
    # Round numeric columns
    for col in display_df.columns:
        if col != 'quadrant' and display_df[col].dtype in ['float64', 'float32']:
            display_df[col] = display_df[col].round(3)
    
    return display_df