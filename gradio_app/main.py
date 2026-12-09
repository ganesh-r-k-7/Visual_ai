"""Visual Intelligence Studio - Gradio Application Entry Point."""
import gradio as gr
from pathlib import Path

from gradio_app.tabs import (
    create_explore_art_tab,
    create_explore_music_tab,
    create_similarity_tab,
    create_quadrant_explorer_tab,
)
from gradio_app.config import MODALITY_INFO


# Custom CSS
css_path = Path(__file__).parent / "assets" / "style.css"
custom_css = css_path.read_text() if css_path.exists() else ""

# Theme
theme = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#F5F6F8",
    body_background_fill_dark="#1a1a2e",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#16213e",
    block_border_width="1px",
    block_border_color="#E5E7EB",
    block_shadow="0 1px 3px rgba(16, 24, 40, 0.05)",
    button_primary_background_fill="#397C83",
    button_primary_background_fill_hover="#2D646A",
    button_secondary_background_fill="#EDF0F3",
    button_secondary_background_fill_hover="#E5E7EB",
    input_background_fill="#FFFFFF",
    input_border_color="#E5E7EB",
    slider_color="#397C83",
)


def build_app() -> gr.Blocks:
    """Build and return the Gradio application."""
    
    with gr.Blocks(
        title="Visual Intelligence Studio",
        fill_height=True,
        elem_id="app_container",
    ) as app:
        # Header
        with gr.Row(elem_id="header"):
            gr.HTML("""
            <div class="app-header">
                <div class="app-header-content">
                    <div class="app-header-title">
                        <h1>Visual Intelligence Studio</h1>
                        <p class="subtitle">Cross-modal exploration of emotion in paintings and music</p>
                    </div>
                </div>
                <div class="app-header-divider"></div>
            </div>
            """)
        
        # Navigation Tabs
        with gr.Tabs(elem_id="main_tabs", selected="explore_art") as tabs:
            create_explore_art_tab()
            create_explore_music_tab()
            create_similarity_tab()
            create_quadrant_explorer_tab()
        
        # Footer
        gr.HTML("""
        <div class="app-footer">
            <p>Visual Intelligence Studio — Cross-modal emotion exploration</p>
            <p>
                Paintings: EmoArt-5k (GPT-4o labels) | 
                Music: DEAM (human ratings) | 
                Features: CLIP, Color Histograms, Interpretable Stats, MFCC, Spectrogram CNN
            </p>
        </div>
        """)
    
    return app


def main():
    """Launch the Gradio application."""
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False,
        inbrowser=True,
        theme=theme,
        css=custom_css,
    )


if __name__ == "__main__":
    main()