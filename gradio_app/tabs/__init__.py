"""Tab modules for Gradio app."""
from .explore_art import create_explore_art_tab
from .explore_music import create_explore_music_tab
from .similarity import create_similarity_tab
from .quadrant_explorer import create_quadrant_explorer_tab

__all__ = [
    "create_explore_art_tab",
    "create_explore_music_tab",
    "create_similarity_tab",
    "create_quadrant_explorer_tab",
]