"""Data models shared across all modules."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass, field


@dataclass
class ConversationItem:
    """Represents one handled viewer prompt and the model's answer."""

    request_id: int
    user_label: str
    raw_message: str
    prompt: str
    prompt_time: str
    reply: str = ""
    reply_time: str = ""
    status: str = "pending"
    source: str = "live"
    user_id: str = ""
    allow_gift_ask: bool = False
    reveal_after_voice: bool = False
    card_frame: tk.Frame | None = field(default=None, repr=False)
    user_bubble: tk.Frame | None = field(default=None, repr=False)
    bot_bubble: tk.Frame | None = field(default=None, repr=False)
    reply_title_label: tk.Label | None = field(default=None, repr=False)
    prompt_label: tk.Label | None = field(default=None, repr=False)
    reply_label: tk.Label | None = field(default=None, repr=False)
    meta_label: tk.Label | None = field(default=None, repr=False)
