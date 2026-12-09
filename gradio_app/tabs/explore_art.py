"""Explore Art tab for Gradio app."""
import gradio as gr
import pandas as pd
from typing import List, Optional, Tuple

from app import (
    load_art_metadata,
    filter_by_quadrant, filter_by_valence, filter_by_arousal,
    filter_by_dominant_emotion, filter_by_style, filter_by_artist,
    apply_filters, get_quadrant_counts,
    random_grid, quadrant_grid, mixed_quadrant_grid,
    DEFAULT_GRID_SIZE,
)
from gradio_app.components import (
    create_gallery, update_gallery,
    create_metadata_panel, update_metadata_panel,
    create_valence_arousal_filters,
    create_style_filter, create_artist_filter, create_emotion_filter,
    create_grid_mode_controls,
    create_status_display, update_status, StatusType,
    create_quadrant_summary_html,
)
from gradio_app.config import MODALITY_INFO, QUADRANT_ORDER, QUADRANT_LABELS


def create_explore_art_tab() -> gr.TabItem:
    """Create the Explore Paintings tab."""
    with gr.TabItem("Explore Paintings", id="explore_art") as tab:
        # Load metadata once (cached)
        art_meta = load_art_metadata()
        initial_counts = get_quadrant_counts(art_meta)
        
        with gr.Row(equal_height=False):
            # Left sidebar - Controls
            with gr.Column(scale=1, min_width=300, elem_classes=["sidebar"]):
                gr.Markdown("### Filters")
                
                # Quadrant filters with counts
                quadrant_filter = gr.CheckboxGroup(
                    choices=[(f"{QUADRANT_LABELS[q]} ({initial_counts.get(q, 0)})", q) for q in QUADRANT_ORDER],
                    label="Emotion Quadrants",
                    value=QUADRANT_ORDER,
                    elem_id="art_quadrants",
                    elem_classes=["quadrant-filters"],
                )
                
                valence_filter, arousal_filter = create_valence_arousal_filters("art", "art")
                
                style_filter = create_style_filter(art_meta, "art")
                artist_filter = create_artist_filter(art_meta, "art")
                emotion_filter = create_emotion_filter(art_meta, "art")
                
                gr.Markdown("---")
                gr.Markdown("### Grid Settings")
                mode_radio, size_slider, seed_input, regenerate_btn = create_grid_mode_controls("art")
                
                # Provenance note
                gr.Markdown(
                    f"*{MODALITY_INFO['art']['label_provenance']}*",
                    elem_classes=["provenance-note"],
                )
            
            # Right side - Gallery + Metadata Panel
            with gr.Column(scale=3):
                # Status display
                status_display = create_status_display("art_explore_status")
                
                # Gallery
                gallery = create_gallery(
                    label="Paintings",
                    columns=4,
                    height=600,
                    elem_id="art_gallery",
                )
                
                # Quadrant summary
                quadrant_summary = gr.HTML(
                    value=create_quadrant_summary_html(initial_counts, "art"),
                    elem_id="art_quadrant_summary",
                    elem_classes=["quadrant-summary"],
                )
                
                # Metadata panel (initially empty)
                metadata_panel = create_metadata_panel("Selected Painting Details", "art_metadata_panel")
        
        # State for selected item
        selected_item_id = gr.State(value=None)
        current_items_df = gr.State(value=None)
        
        # Event handlers
        def on_regenerate(
            quadrants: List[str],
            valence: List[str],
            arousal: List[str],
            emotions: List[str],
            styles: List[str],
            artists: List[str],
            grid_mode: str,
            grid_size: int,
            seed: Optional[int],
        ) -> Tuple[pd.DataFrame, List, str, Optional[str]]:
            """Regenerate grid based on filters and settings."""
            # Apply filters
            filtered = apply_filters(
                art_meta,
                quadrants=quadrants,
                valence=valence,
                arousal=arousal,
                emotions=emotions,
                styles=styles,
                artists=artists,
            )
            
            if len(filtered) == 0:
                empty_msg = "No paintings match the current filters."
                status_html = update_status(None, empty_msg, StatusType.EMPTY)
                return filtered, [], status_html, None
            
            # Generate grid based on mode
            if grid_mode == "random":
                result = random_grid("art", n=grid_size, quadrants=quadrants, seed=seed)
            elif grid_mode == "quadrant":
                n_per = max(1, grid_size // 4)
                result = quadrant_grid("art", n_per_quadrant=n_per, seed=seed)
            elif grid_mode == "mixed":
                result = mixed_quadrant_grid("art", n=grid_size, seed=seed)
            else:
                result = random_grid("art", n=grid_size, quadrants=quadrants, seed=seed)
            
            # Update gallery
            gallery_data = update_gallery(gallery, result, "art")
            
            # Status
            counts = get_quadrant_counts(result)
            status_html = update_status(
                None,
                f"Showing {len(result)} paintings",
                StatusType.INFO,
                create_quadrant_summary_html(counts, "art")
            )
            
            return result, gallery_data, status_html, None
        
        def on_gallery_select(evt: gr.SelectData, current_df: pd.DataFrame) -> Tuple[Optional[str], str]:
            """Handle gallery item selection."""
            if evt.index is None or current_df is None or len(current_df) == 0:
                return None, update_metadata_panel(None, None, "art")
            
            if evt.index >= len(current_df):
                return None, update_metadata_panel(None, None, "art")
            
            selected_row = current_df.iloc[evt.index]
            item_id = selected_row['item_id']
            panel_html = update_metadata_panel(None, selected_row, "art")
            return item_id, panel_html
        
        def on_clear_selection() -> Tuple[None, str]:
            """Clear selection."""
            return None, update_metadata_panel(None, None, "art")
        
        # Wire up events
        regenerate_btn.click(
            fn=on_regenerate,
            inputs=[
                quadrant_filter, valence_filter, arousal_filter,
                emotion_filter, style_filter, artist_filter,
                mode_radio, size_slider, seed_input,
            ],
            outputs=[current_items_df, gallery, status_display, selected_item_id],
        )
        
        gallery.select(
            fn=on_gallery_select,
            inputs=[current_items_df],
            outputs=[selected_item_id, metadata_panel],
        )
        
        # Initial load
        initial_grid = random_grid("art", n=DEFAULT_GRID_SIZE, seed=42)
        initial_gallery = update_gallery(gallery, initial_grid, "art")
        initial_status = update_status(
            None,
            f"Showing {len(initial_grid)} paintings",
            StatusType.INFO,
            create_quadrant_summary_html(get_quadrant_counts(initial_grid), "art")
        )
        
        # Set initial values
        gallery.value = initial_gallery
        status_display.value = initial_status
        current_items_df.value = initial_grid
    
    return tab