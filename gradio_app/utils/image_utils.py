"""Image utilities for Gradio app - on-demand thumbnail loading."""
from pathlib import Path
from typing import Optional, Union
import base64
from io import BytesIO

from PIL import Image
from app import get_thumb_path, load_thumb, THUMB_SIZE


# Cache for loaded thumbnails (LRU would be better but this is simple)
_thumbnail_cache: dict[str, Image.Image] = {}
_MAX_CACHE_SIZE = 100


def get_thumbnail_path(item_id: str, modality: str) -> Path:
    """Get the filesystem path to a thumbnail."""
    return get_thumb_path(item_id, modality)


def load_thumbnail(item_id: str, modality: str) -> Optional[Image.Image]:
    """
    Load a thumbnail on demand with caching.
    
    Args:
        item_id: Item identifier (e.g., 'art_00001' or 'mus_00002')
        modality: 'art' or 'music'
    
    Returns:
        PIL Image or None if not found
    """
    cache_key = f"{modality}:{item_id}"
    
    if cache_key in _thumbnail_cache:
        return _thumbnail_cache[cache_key]
    
    try:
        img = load_thumb(item_id, modality)
        # Ensure consistent size
        if img.size != (THUMB_SIZE, THUMB_SIZE):
            img = img.resize((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
        
        # Manage cache size
        if len(_thumbnail_cache) >= _MAX_CACHE_SIZE:
            # Remove oldest entry (simple FIFO)
            oldest = next(iter(_thumbnail_cache))
            del _thumbnail_cache[oldest]
        
        _thumbnail_cache[cache_key] = img
        return img
    except FileNotFoundError:
        return None
    except Exception:
        return None


def encode_image_base64(img: Image.Image, format: str = "JPEG", quality: int = 85) -> str:
    """Encode PIL image as base64 data URL."""
    buffered = BytesIO()
    img.save(buffered, format=format, quality=quality)
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/{format.lower()};base64,{img_str}"


def placeholder_image(text: str = "No Image", size: tuple = (THUMB_SIZE, THUMB_SIZE)) -> Image.Image:
    """Create a placeholder image with text."""
    img = Image.new('RGB', size, color='#f0f2f5')
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(img)
    
    # Try to use a default font
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    
    # Center the text
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (size[0] - text_w) // 2
    y = (size[1] - text_h) // 2
    draw.text((x, y), text, fill='#95a5a6', font=font)
    
    return img


def prepare_gallery_items(items_df, modality: str) -> list:
    """
    Prepare gallery items for Gradio Gallery component.
    
    Returns list of tuples: (image_path, caption) or (PIL.Image, caption)
    Gradio Gallery accepts file paths, PIL images, or numpy arrays.
    """
    results = []
    for _, row in items_df.iterrows():
        item_id = row['item_id']
        quadrant = row.get('quadrant', '')
        valence = row.get('valence', '')
        arousal = row.get('arousal', '')
        
        # Create caption with metadata
        caption_parts = [f"ID: {item_id}"]
        if quadrant:
            caption_parts.append(f"Quadrant: {quadrant}")
        if valence:
            caption_parts.append(f"Valence: {valence}")
        if arousal:
            caption_parts.append(f"Arousal: {arousal}")
        caption = " | ".join(caption_parts)
        
        # Get thumbnail path (Gradio can serve file paths directly)
        thumb_path = get_thumbnail_path(item_id, modality)
        if thumb_path.exists():
            results.append((str(thumb_path), caption))
        else:
            # Fallback: load and use PIL image
            img = load_thumbnail(item_id, modality)
            if img:
                results.append((img, caption))
            else:
                # Placeholder
                placeholder = placeholder_image(f"Missing\n{item_id}")
                results.append((placeholder, caption))
    
    return results