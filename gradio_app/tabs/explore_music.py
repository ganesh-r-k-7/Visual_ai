"""Explore Music tab for Gradio app."""
import gradio as gr
import pandas as pd
from typing import List, Optional, Tuple

from app import (
    load_music_metadata,
    filter_by_quadrant, filter_by_valence, filter_by_arousal,
    filter_by_continuous_valence_arousal, apply_filters, get_quadrant_counts,
    random_grid, quadrant_grid, mixed_quadrant_grid,
    DEFAULT_GRID_SIZE,
)
from gradio_app.components import (
    create_gallery, update_gallery,
    create_metadata_panel, update_metadata_panel,
    create_valence_arousal_filters,
    create_continuous_sliders, create_grid_mode_controls,
    create_status_display, update_status, StatusType,
    create_quadrant_summary_html,
    create_audio_player, update_audio_player,
)
from gradio_app.config import MODALITY_INFO, QUADRANT_ORDER, QUADRANT_LABELS


def create_explore_music_tab() -> gr.TabItem:
    """Create the Explore Music tab."""
    with gr.TabItem("Explore Music", id="explore_music") as tab:
        # Load metadata once (cached)
        music_meta = load_music_metadata()
        initial_counts = get_quadrant_counts(music_meta)
        
        with gr.Row(equal_height=False):
            # Left sidebar - Controls
            with gr.Column(scale=1, min_width=300, elem_classes=["sidebar"]):
                gr.Markdown("### Filters")
                
                # Quadrant filters with counts
                quadrant_filter = gr.CheckboxGroup(
                    choices=[(f"{QUADRANT_LABELS[q]} ({initial_counts.get(q, 0)})", q) for q in QUADRANT_ORDER],
                    label="Emotion Quadrants",
                    value=QUADRANT_ORDER,
                    elem_id="music_quadrants",
                    elem_classes=["quadrant-filters"],
                )
                
                valence_filter, arousal_filter = create_valence_arousal_filters("music", "music")
                
                valence_slider, arousal_slider = create_continuous_sliders(music_meta, "music")
                
                gr.Markdown("---")
                gr.Markdown("### Grid Settings")
                mode_radio, size_slider, seed_input, regenerate_btn = create_grid_mode_controls("music")
                
                # Provenance note
                gr.Markdown(
                    f"*{MODALITY_INFO['music']['label_provenance']}*",
                    elem_classes=["provenance-note"],
                )
            
            # Right side - Gallery + Metadata Panel + Audio
            with gr.Column(scale=3):
                # Status display
                status_display = create_status_display("music_explore_status")
                
                # Gallery
                gallery = create_gallery(
                    label="Music Tracks (Spectrograms)",
                    columns=4,
                    height=600,
                    elem_id="music_gallery",
                )
                
                # Quadrant summary
                quadrant_summary = gr.HTML(
                    value=create_quadrant_summary_html(initial_counts, "music"),
                    elem_id="music_quadrant_summary",
                    elem_classes=["quadrant-summary"],
                )
                
                # Metadata panel
                metadata_panel = create_metadata_panel("Selected Track Details", "music_metadata_panel")
                
                # Audio player
                audio_player, audio_info = create_audio_player("Audio Preview (45s)", "music_audio_player")
        
        # State for selected item
        selected_item_id = gr.State(value=None)
        current_items_df = gr.State(value=None)
        
        # Event handlers
        def on_regenerate(
            quadrants: List[str],
            valence: List[str],
            arousal: List[str],
            valence_range: Tuple[float, float],
            arousal_range: Tuple[float, float],
            grid_mode: str,
            grid_size: int,
            seed: Optional[int],
        ) -> Tuple[pd.DataFrame, List, str, Optional[str]]:
            """Regenerate grid based on filters and settings."""
            # Apply filters
            filtered = apply_filters(
                music_meta,
                quadrants=quadrants,
                valence=valence,
                arousal=arousal,
                valence_range=valence_range,
                arousal_range=arousal_range,
            )
            
            if len(filtered) == 0:
                empty_msg = "No music tracks match the current filters."
                status_html = update_status(None, empty_msg, StatusType.EMPTY)
                return filtered, [], status_html, None
            
            # Generate grid based on mode
            if grid_mode == "random":
                result = random_grid("music", n=grid_size, quadrants=quadrants, seed=seed)
            elif grid_mode == "quadrant":
                n_per = max(1, grid_size // 4)
                result = quadrant_grid("music", n_per_quadrant=n_per, seed=seed)
            elif grid_mode == "mixed":
                result = mixed_quadrant_grid("music", n=grid_size, seed=seed)
            else:
                result = random_grid("music", n=grid_size, quadrants=quadrants, seed=seed)
            
            # Update gallery
            gallery_data = update_gallery(gallery, result, "music")
            
            # Status
            counts = get_quadrant_counts(result)
            status_html = update_status(
                None,
                f"Showing {len(result)} music tracks",
                StatusType.INFO,
                create_quadrant_summary_html(counts, "music")
            )
            
            return result, gallery_data, status_html, None
        
        def on_gallery_select(evt: gr.SelectData, current_df: pd.DataFrame) -> Tuple[Optional[str], str, Optional[str], str, bool, bool]:
            """Handle gallery item selection."""
            if evt.index is None or current_df is None or len(current_df) == 0:
                audio_path, info_md, audio_vis, info_vis = update_audio_player(None, None, None, music_meta)
                return None, update_metadata_panel(None, None, "music"), audio_path, info_md, audio_vis, info_vis
            
            if evt.index >= len(current_df):
                audio_path, info_md, audio_vis, info_vis = update_audio_player(None, None, None, music_meta)
                return None, update_metadata_panel(None, None, "music"), audio_path, info_md, audio_vis, info_vis
            
            selected_row = current_df.iloc[evt.index]
            item_id = selected_row['item_id']
            panel_html = update_metadata_panel(None, selected_row, "music")
            
            # Update audio player
            audio_path, info_md, audio_vis, info_vis = update_audio_player(None, None, item_id, music_meta)
            
            return item_id, panel_html, audio_path, info_md, audio_vis, info_vis
        
        # Wire up events
        regenerate_btn.click(
            fn=on_regenerate,
            inputs=[
                quadrant_filter, valence_filter, arousal_filter,
                valence_slider, arousal_slider,
                mode_radio, size_slider, seed_input,
            ],
            outputs=[current_items_df, gallery, status_display, selected_item_id],
        )
        
        gallery.select(
            fn=on_gallery_select,
            inputs=[current_items_df],
            outputs=[selected_item_id, metadata_panel, audio_player, audio_info, audio_player, audio_info],
        )
        
        # Initial load
        initial_grid = random_grid("music", n=DEFAULT_GRID_SIZE, seed=42)
        initial_gallery = update_gallery(gallery, initial_grid, "music")
        initial_status = update_status(
            None,
            f"Showing {len(initial_grid)} music tracks",
            StatusType.INFO,
            create_quadrant_summary_html(get_quadrant_counts(initial_grid), "music")
        )
        
        # Set initial values
        gallery.value = initial_gallery
        status_display.value = initial_status
        current_items_df.value = initial_grid
    
    return tab