"""Status display components for Gradio app."""
import gradio as gr
from enum import Enum
from typing import Optional

from app import QUADRANT_ORDER, QUADRANT_LABELS
from gradio_app.config import QUADRANT_COLORS


class StatusType(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    EMPTY = "empty"
    SUCCESS = "success"


def create_status_display(
    elem_id: Optional[str] = None,
) -> gr.HTML:
    """Create an HTML component for status messages."""
    return gr.HTML(
        value="",
        elem_id=elem_id,
        elem_classes=["status-display"],
    )


def update_status(
    display: gr.HTML,
    message: str,
    status_type: StatusType = StatusType.INFO,
    details: Optional[str] = None,
) -> str:
    """
    Update status display with message.
    
    Args:
        display: Gradio HTML component
        message: Main status message
        status_type: Type of status (info, warning, error, empty, success)
        details: Optional additional details
    
    Returns:
        HTML string for the status display
    """
    css_class = f"status-{status_type.value}"
    
    if status_type == StatusType.EMPTY:
        html = f'''
        <div class="{css_class}">
            <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">🔍</div>
            <div>{message}</div>
            {f'<div style="font-size: 0.8rem; color: #95a5a6; margin-top: 0.5rem;">{details}</div>' if details else ''}
        </div>
        '''
    else:
        icons = {
            StatusType.INFO: "ℹ️",
            StatusType.WARNING: "⚠️",
            StatusType.ERROR: "❌",
            StatusType.SUCCESS: "✅",
        }
        icon = icons.get(status_type, "ℹ️")
        html = f'''
        <div class="{css_class}">
            <span style="margin-right: 0.5rem;">{icon}</span>
            <span>{message}</span>
            {f'<span style="margin-left: 1rem; font-size: 0.85rem; opacity: 0.8;">{details}</span>' if details else ''}
        </div>
        '''
    
    return html


def create_quadrant_summary_html(quadrant_counts: Dict[str, int], modality: str) -> str:
    """Create HTML summary of quadrant counts."""
    from app import QUADRANT_LABELS
    from gradio_app.config import QUADRANT_COLORS
    
    items = []
    for q in QUADRANT_ORDER:
        count = quadrant_counts.get(q, 0)
        label = QUADRANT_LABELS.get(q, q)
        color = QUADRANT_COLORS.get(q, '#95a5a6')
        items.append(f'''
            <div style="display: flex; align-items: center; gap: 0.5rem; margin: 0.25rem 0;">
                <span style="width: 12px; height: 12px; border-radius: 50%; background: {color}; flex-shrink: 0;"></span>
                <span style="flex: 1; font-size: 0.85rem;">{label}</span>
                <span style="font-weight: 600; color: {color};">{count}</span>
            </div>
        ''')
    
    total = sum(quadrant_counts.values())
    modality_name = "Paintings" if modality == "art" else "Music Tracks"
    
    return f'''
    <div style="padding: 0.5rem; background: #f8f9fa; border-radius: 6px; font-size: 0.85rem;">
        <div style="font-weight: 600; margin-bottom: 0.5rem;">Showing {total} {modality_name}</div>
        {''.join(items)}
    </div>
    '''