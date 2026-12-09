"""Visual Intelligence Studio - Shared Core Library."""
from .config import (
    ROOT, DATA, ART_DIR, MUSIC_DIR, FEATURES_DIR, RESULTS_DIR,
    ART_FEATURE_SPECS, MUSIC_FEATURE_SPECS,
    QUADRANT_ORDER, QUADRANT_LABELS, VALENCE_VALUES, AROUSAL_VALUES,
    THUMB_SIZE, DEFAULT_K, DEFAULT_GRID_SIZE,
)
from .data_loader import (
    load_art_metadata, load_music_metadata,
    load_art_ids, load_music_ids,
    load_art_features, load_music_features,
    load_art_stats_columns, load_music_audiostats_columns,
    validate_alignment,
    get_thumb_path, get_audio_path, get_mel_path,
    load_thumb, load_audio,
)
from .similarity import (
    l2_normalize, cosine_sim, knn_indices, knn_indices_batch,
    neighbour_agreement, get_feature_matrix,
)
from .filters import (
    filter_by_quadrant, filter_by_valence, filter_by_arousal,
    filter_by_dominant_emotion, filter_by_style, filter_by_artist,
    filter_by_continuous_valence_arousal, filter_by_item_ids,
    get_quadrant_counts, get_available_styles, get_available_artists,
    get_available_emotions, apply_filters, balanced_sample_per_quadrant,
)
from .grid import (
    random_grid, quadrant_grid, mixed_quadrant_grid, similarity_grid,
    similarity_grid_from_vector, get_feature_spaces, get_group_columns,
    extract_artist, add_artist_column,
)

__all__ = [
    # config
    "ROOT", "DATA", "ART_DIR", "MUSIC_DIR", "FEATURES_DIR", "RESULTS_DIR",
    "ART_FEATURE_SPECS", "MUSIC_FEATURE_SPECS",
    "QUADRANT_ORDER", "QUADRANT_LABELS", "VALENCE_VALUES", "AROUSAL_VALUES",
    "THUMB_SIZE", "DEFAULT_K", "DEFAULT_GRID_SIZE",
    # data_loader
    "load_art_metadata", "load_music_metadata",
    "load_art_ids", "load_music_ids",
    "load_art_features", "load_music_features",
    "load_art_stats_columns", "load_music_audiostats_columns",
    "validate_alignment",
    "get_thumb_path", "get_audio_path", "get_mel_path",
    "load_thumb", "load_audio",
    # similarity
    "l2_normalize", "cosine_sim", "knn_indices", "knn_indices_batch",
    "neighbour_agreement", "get_feature_matrix",
    # filters
    "filter_by_quadrant", "filter_by_valence", "filter_by_arousal",
    "filter_by_dominant_emotion", "filter_by_style", "filter_by_artist",
    "filter_by_continuous_valence_arousal", "filter_by_item_ids",
    "get_quadrant_counts", "get_available_styles", "get_available_artists",
    "get_available_emotions", "apply_filters", "balanced_sample_per_quadrant",
    # grid
    "random_grid", "quadrant_grid", "mixed_quadrant_grid", "similarity_grid",
    "similarity_grid_from_vector", "get_feature_spaces", "get_group_columns",
    "extract_artist", "add_artist_column",
]