"""Central configuration: paths, feature specs, column names, constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"

ART_DIR = DATA / "art"
ART_META = ART_DIR / "metadata.csv"
ART_THUMBS = ART_DIR / "thumbs"

MUSIC_DIR = DATA / "music"
MUSIC_META = MUSIC_DIR / "metadata.csv"
MUSIC_THUMBS = MUSIC_DIR / "thumbs"
MUSIC_MELS = MUSIC_DIR / "mels"
MUSIC_AUDIO_ROOT = DATA / "DEAM_audio"

FEATURES_DIR = DATA / "features"
RESULTS_DIR = DATA / "results"

ART_FEATURE_SPECS = {
    "colorhist": {"file": "art_colorhist.npy", "dim": 128, "dtype": "float32", "desc": "HSV histogram (8x4x4)"},
    "stats": {"file": "art_stats.npy", "dim": 5, "dtype": "float32", "desc": "Interpretable stats"},
    "clip": {"file": "art_clip.npy", "dim": 512, "dtype": "float32", "desc": "CLIP ViT-B/32 embeddings"},
}
ART_STATS_COLUMNS_FILE = "art_stats_columns.txt"
ART_IDS_FILE = "art_ids.npy"

MUSIC_FEATURE_SPECS = {
    "mfcc": {"file": "music_mfcc.npy", "dim": 40, "dtype": "float32", "desc": "MFCC mean+std (1..20)"},
    "audiostats": {"file": "music_audiostats.npy", "dim": 5, "dtype": "float32", "desc": "Audio stats (RMS, centroid, rolloff, ZCR)"},
    "cnn": {"file": "music_cnn.npy", "dim": 512, "dtype": "float32", "desc": "ResNet18 spectrogram embeddings"},
}
MUSIC_AUDIOSTATS_COLUMNS_FILE = "music_audiostats_columns.txt"
MUSIC_IDS_FILE = "music_ids.npy"

QUADRANT_ORDER = ["pos_high", "pos_low", "neg_high", "neg_low"]
QUADRANT_LABELS = {
    "pos_high": "Positive / High Arousal",
    "pos_low": "Positive / Low Arousal",
    "neg_high": "Negative / High Arousal",
    "neg_low": "Negative / Low Arousal",
}

VALENCE_VALUES = ["Positive", "Negative"]
AROUSAL_VALUES = ["High", "Low"]

THUMB_SIZE = 256
DEFAULT_K = 10
DEFAULT_GRID_SIZE = 16