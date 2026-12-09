"""Similarity Grid tab for Gradio app."""
import gradio as gr
import pandas as pd
from typing import List, Optional, Tuple

from app import (
    load_art_metadata, load_music_metadata,
    get_feature_spaces, get_group_columns,
    similarity_grid,
)
from gradio_app.components import (
    create_gallery, update_gallery,
    create_metadata_panel, update_metadata_panel,
    create_feature_space_selector, create_similarity_controls,
    create_status_display, update_status, StatusType,
    create_audio_player, update_audio_player,
)
from gradio_app.config import MODALITY_INFO, FEATURE_SPACE_DESCRIPTIONS


def create_similarity_tab() -> gr.TabItem:
    """Create the Feature-Based Similarity tab."""
    with gr.TabItem("🔍 Feature-Based Similarity", id="similarity") as tab:
        # Load metadata for both modalities
        art_meta = load_art_metadata()
        music_meta = load_music_metadata()
        
        with gr.Row(equal_height=False):
            # Left sidebar - Controls
            with gr.Column(scale=1, min_width=320, elem_classes=["sidebar"]):
                gr.Markdown("### Modality")
                modality_radio = gr.Radio(
                    choices=[("🎨 Paintings", "art"), ("🎵 Music", "music")],
                    value="art",
                    label="Dataset",
                    elem_id="sim_modality",
                )
                
                gr.Markdown("### Feature Space")
                # Initial feature space selector for art
                feature_dropdown, feature_desc = create_feature_space_selector("art", "sim")
                
                gr.Markdown("### Seed Item")
                seed_dropdown = gr.Dropdown(
                    label="Seed Item",
                    choices=_format_item_choices(art_meta),
                    value=art_meta.iloc[0]['item_id'] if len(art_meta) > 0 else None,
                    elem_id="sim_seed_item",
                    allow_custom_value=False,
                )
                
                gr.Markdown("### Search Settings")
                size_slider = gr.Slider(
                    minimum=4,
                    maximum=32,
                    value=16,
                    step=4,
                    label="Number of Neighbors",
                    elem_id="sim_grid_size",
                )
                
                exclude_checkbox = gr.Checkbox(
                    label="Exclude same group (style/artist)",
                    value=False,
                    elem_id="sim_exclude_group",
                )
                
                group_dropdown = gr.Dropdown(
                    choices=[("Style", "style"), ("Artist", "artist")],
                    value="style",
                    label="Group By",
                    elem_id="sim_group_column",
                )
                
                seed_input = gr.Number(
                    value=42,
                    label="Random Seed",
                    precision=0,
                    elem_id="sim_seed",
                )
                
                find_btn = gr.Button(
                    "Find Similar",
                    variant="primary",
                    elem_id="sim_find_btn",
                    elem_classes=["btn-primary"],
                )
                
                # Provenance notes
                provenance_display = gr.Markdown(
                    value=MODALITY_INFO['art']['label_provenance'],
                    elem_classes=["provenance-note"],
                )
            
            # Right side - Results
            with gr.Column(scale=3):
                # Status display
                status_display = create_status_display("sim_status")
                
                # Seed item display (prominent)
                with gr.Group(elem_classes=["similarity-header"]):
                    gr.Markdown("### Seed Item")
                    with gr.Row():
                        seed_thumb = gr.Image(
                            label="Seed Thumbnail",
                            show_label=False,
                            height=150,
                            width=150,
                            elem_id="sim_seed_thumb",
                            container=False,
                        )
                        seed_info = gr.HTML(
                            value="<div class='metadata-panel'><h4>Select a seed item</h4></div>",
                            elem_id="sim_seed_info",
                        )
                
                # Neighbors gallery
                gr.Markdown("### Similar Items (Nearest Neighbors)")
                neighbors_gallery = create_gallery(
                    label="Nearest Neighbors",
                    columns=4,
                    height=500,
                    elem_id="sim_neighbors_gallery",
                )
                
                # Metadata panel for selected neighbor
                metadata_panel = create_metadata_panel("Selected Neighbor Details", "sim_metadata_panel")
                
                # Audio player for music
                audio_player, audio_info = create_audio_player("Audio Preview (45s)", "sim_audio_player")
        
        # State
        current_modality = gr.State(value="art")
        current_meta = gr.State(value=art_meta)
        current_neighbors = gr.State(value=None)
        selected_neighbor_id = gr.State(value=None)
        
        # Event handlers
        def on_modality_change(modality: str) -> Tuple:
            """Handle modality change."""
            if modality == "art":
                meta = art_meta
                feature_spaces = get_feature_spaces("art")
                group_cols = get_group_columns("art")
                provenance = MODALITY_INFO['art']['label_provenance']
                seed_choices = _format_item_choices(art_meta)
            else:
                meta = music_meta
                feature_spaces = get_feature_spaces("music")
                group_cols = get_group_columns("music")
                provenance = MODALITY_INFO['music']['label_provenance']
                seed_choices = _format_item_choices(music_meta)
            
            # Update feature space dropdown
            descriptions = FEATURE_SPACE_DESCRIPTIONS[modality]
            feature_choices = [(descriptions[s]["label"], s) for s in feature_spaces]
            feature_desc = f"*{descriptions[feature_spaces[0]]['description']}*"
            
            # Update seed dropdown
            seed_val = seed_choices[0][1] if seed_choices else None
            
            # Update group column dropdown
            group_choices = [(c.capitalize(), c) for c in group_cols]
            group_vis = len(group_cols) > 0
            
            # Update exclude checkbox visibility
            exclude_vis = len(group_cols) > 0
            
            return (
                meta,  # current_meta
                gr.Dropdown(choices=feature_choices, value=feature_spaces[0]),  # feature_dropdown
                feature_desc,  # feature_desc
                gr.Dropdown(choices=seed_choices, value=seed_val),  # seed_dropdown
                gr.Dropdown(choices=group_choices, value=group_cols[0] if group_cols else None, visible=group_vis),  # group_dropdown
                gr.Checkbox(visible=exclude_vis),  # exclude_checkbox
                provenance,  # provenance_display
                gr.update(visible=(modality == "music")),  # audio_player visible
                gr.update(visible=(modality == "music")),  # audio_info visible
            )
        
        def on_feature_space_change(feature_space: str, modality: str) -> str:
            """Update feature space description."""
            descriptions = FEATURE_SPACE_DESCRIPTIONS[modality]
            return f"*{descriptions[feature_space]['description']}*"
        
        def on_find_similar(
            modality: str,
            meta: pd.DataFrame,
            seed_item_id: str,
            feature_space: str,
            grid_size: int,
            exclude_same_group: bool,
            group_column: Optional[str],
            seed: Optional[int],
        ) -> Tuple:
            """Find similar items to seed."""
            if seed_item_id is None:
                status_html = update_status(None, "Please select a seed item", StatusType.WARNING)
                return status_html, None, None, None, None, None, None, None, None
            
            try:
                neighbors = similarity_grid(
                    modality=modality,
                    seed_item_id=seed_item_id,
                    feature_space=feature_space,
                    n=grid_size,
                    k=max(50, grid_size * 3),  # Search more candidates
                    exclude_same_group=exclude_same_group,
                    group_column=group_column if exclude_same_group else None,
                    seed=seed,
                )
                
                if len(neighbors) == 0:
                    status_html = update_status(None, "No similar items found", StatusType.WARNING)
                    return status_html, None, None, None, None, None, None, None, None
                
                # Update gallery
                gallery_data = update_gallery(neighbors_gallery, neighbors, modality)
                
                # Get seed item details
                seed_row = meta[meta['item_id'] == seed_item_id]
                if len(seed_row) > 0:
                    seed_row = seed_row.iloc[0]
                    seed_thumb_path = _get_thumb_path_str(seed_item_id, modality)
                    seed_info_html = update_metadata_panel(None, seed_row, modality)
                else:
                    seed_thumb_path = None
                    seed_info_html = "<div class='metadata-panel'><h4>Seed item not found</h4></div>"
                
                # Status
                status_html = update_status(
                    None,
                    f"Found {len(neighbors)} similar items using {feature_space}",
                    StatusType.SUCCESS,
                )
                
                return (
                    status_html,
                    neighbors,  # current_neighbors
                    gallery_data,
                    seed_thumb_path,
                    seed_info_html,
                    None,  # metadata_panel (cleared)
                    None,  # audio_player
                    None,  # audio_info
                    None,  # audio visibility
                )
            except Exception as e:
                status_html = update_status(None, f"Error: {str(e)}", StatusType.ERROR)
                return status_html, None, None, None, None, None, None, None, None
        
        def on_neighbor_select(
            evt: gr.SelectData,
            current_neighbors: pd.DataFrame,
            modality: str,
            meta: pd.DataFrame,
        ) -> Tuple:
            """Handle neighbor selection - can become new seed."""
            if evt.index is None or current_neighbors is None or len(current_neighbors) == 0:
                return None, None, None, None, None, None
            
            if evt.index >= len(current_neighbors):
                return None, None, None, None, None, None
            
            selected_row = current_neighbors.iloc[evt.index]
            item_id = selected_row['item_id']
            
            # Update metadata panel
            panel_html = update_metadata_panel(None, selected_row, modality)
            
            # Update audio player for music
            if modality == "music":
                audio_path, info_md, audio_vis, info_vis = update_audio_player(None, None, item_id, meta)
                return (
                    item_id,  # selected_neighbor_id
                    panel_html,
                    audio_path,
                    info_md,
                    audio_vis,
                    info_vis,
                )
            else:
                return (
                    item_id,
                    panel_html,
                    None, None, False, False,
                )
        
        def on_use_as_seed(
            selected_id: Optional[str],
            modality: str,
            meta: pd.DataFrame,
        ) -> Tuple:
            """Use selected neighbor as new seed."""
            if selected_id is None:
                return gr.update(), gr.update(), gr.update()
            
            # Update seed dropdown
            seed_row = meta[meta['item_id'] == selected_id]
            if len(seed_row) > 0:
                seed_row = seed_row.iloc[0]
                seed_thumb_path = _get_thumb_path_str(selected_id, modality)
                seed_info_html = update_metadata_panel(None, seed_row, modality)
                return (
                    gr.Dropdown(value=selected_id),  # seed_dropdown
                    seed_thumb_path,  # seed_thumb
                    seed_info_html,  # seed_info
                )
            return gr.update(), gr.update(), gr.update()
        
        # Wire up events
        modality_radio.change(
            fn=on_modality_change,
            inputs=[modality_radio],
            outputs=[
                current_meta, feature_dropdown, feature_desc,
                seed_dropdown, group_dropdown, exclude_checkbox,
                provenance_display, audio_player, audio_info,
            ],
        )
        
        feature_dropdown.change(
            fn=on_feature_space_change,
            inputs=[feature_dropdown, current_modality],
            outputs=[feature_desc],
        )
        
        find_btn.click(
            fn=on_find_similar,
            inputs=[
                current_modality, current_meta,
                seed_dropdown, feature_dropdown,
                size_slider, exclude_checkbox, group_dropdown, seed_input,
            ],
            outputs=[
                status_display, current_neighbors, neighbors_gallery,
                seed_thumb, seed_info, metadata_panel,
                audio_player, audio_info, audio_player,
            ],
        )
        
        neighbors_gallery.select(
            fn=on_neighbor_select,
            inputs=[current_neighbors, current_modality, current_meta],
            outputs=[selected_neighbor_id, metadata_panel, audio_player, audio_info, audio_player, audio_info],
        )
        
        # Add a button to use selected neighbor as seed
        use_as_seed_btn = gr.Button(
            "Use as Seed",
            variant="secondary",
            elem_id="sim_use_as_seed",
            visible=False,  # Show when neighbor selected
        )
        
        # We'll handle this via a separate click event or make the seed_dropdown update directly
        # For now, let's add a simple approach: when neighbor is selected, update seed dropdown
        
        # Initial load
        initial_seed = art_meta.iloc[0]['item_id'] if len(art_meta) > 0 else None
        initial_seed_row = art_meta[art_meta['item_id'] == initial_seed].iloc[0] if initial_seed else None
        initial_seed_thumb = _get_thumb_path_str(initial_seed, "art") if initial_seed else None
        initial_seed_info = update_metadata_panel(None, initial_seed_row, "art") if initial_seed_row is not None else ""
        
        seed_dropdown.value = initial_seed
        seed_thumb.value = initial_seed_thumb
        seed_info.value = initial_seed_info
    
    return tab


def _format_item_choices(meta: pd.DataFrame) -> List[Tuple[str, str]]:
    """Format item choices for dropdown."""
    choices = []
    for _, row in meta.iterrows():
        item_id = row['item_id']
        quadrant = row.get('quadrant', '')
        if 'dominant_emotion' in row:
            emotion = row.get('dominant_emotion', '')
            label = f"{item_id} ({quadrant}, {emotion})"
        else:
            v_mean = row.get('valence_mean', 0)
            a_mean = row.get('arousal_mean', 0)
            label = f"{item_id} ({quadrant}, V:{v_mean:.1f} A:{a_mean:.1f})"
        choices.append((label, item_id))
    return choices


def _get_thumb_path_str(item_id: str, modality: str) -> Optional[str]:
    """Get thumbnail path as string."""
    from app import get_thumb_path
    path = get_thumb_path(item_id, modality)
    if path.exists():
        return str(path)
    return None