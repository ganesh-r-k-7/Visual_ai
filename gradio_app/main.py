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
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="white",
    body_background_fill_dark="#1a1a2e",
    block_background_fill="white",
    block_background_fill_dark="#16213e",
    block_border_width="1px",
    block_border_color="#eaecef",
    block_shadow="0 1px 3px rgba(0,0,0,0.05)",
    button_primary_background_fill="#3498db",
    button_primary_background_fill_hover="#2980b9",
    button_secondary_background_fill="#ecf0f1",
    button_secondary_background_fill_hover="#dfe6e9",
    input_background_fill="white",
    input_border_color="#dfe6e9",
    slider_color="#3498db",
)


def build_app() -> gr.Blocks:
    """Build and return the Gradio application."""
    
    with gr.Blocks(
        title="Visual Intelligence Studio",
        fill_height=True,
    ) as app:
        # Header
        with gr.Row(elem_id="header"):
            gr.HTML("""
            <div style="text-align: center; padding: 1.5rem 1rem; background: linear-gradient(135deg, #1a252f 0%, #2c3e50 100%); border-radius: 12px; margin-bottom: 1rem;">
                <h1 style="margin: 0; color: white; font-size: 2rem; font-weight: 700;">Visual Intelligence Studio</h1>
                <p style="margin: 0.5rem 0 0 0; color: rgba(255,255,255,0.7); font-size: 1rem;">
                    Cross-modal exploration of emotion in paintings and music
                </p>
                <div style="margin-top: 1rem; display: flex; justify-content: center; gap: 1.5rem; flex-wrap: wrap;">
                    <span style="background: rgba(52,152,219,0.2); color: #3498db; padding: 0.35rem 1rem; border-radius: 999px; font-size: 0.8rem; font-weight: 500;">🎨 Paintings (EmoArt-5k)</span>
                    <span style="background: rgba(46,204,113,0.2); color: #2ecc71; padding: 0.35rem 1rem; border-radius: 999px; font-size: 0.8rem; font-weight: 500;">🎵 Music (DEAM)</span>
                    <span style="background: rgba(243,156,18,0.2); color: #f39c12; padding: 0.35rem 1rem; border-radius: 999px; font-size: 0.8rem; font-weight: 500;">🔍 Feature Similarity</span>
                    <span style="background: rgba(142,68,173,0.2); color: #8e44ad; padding: 0.35rem 1rem; border-radius: 999px; font-size: 0.8rem; font-weight: 500;">📊 Quadrant Analysis</span>
                </div>
            </div>
            """)
        
        # Main tabs
        with gr.Tabs(elem_id="main_tabs", selected="explore_art") as tabs:
            create_explore_art_tab()
            create_explore_music_tab()
            create_similarity_tab()
            create_quadrant_explorer_tab()
        
        # Footer
        gr.HTML("""
        <div style="text-align: center; padding: 1.5rem; color: #7f8c8d; font-size: 0.8rem; border-top: 1px solid #eaecef; margin-top: 1rem;">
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