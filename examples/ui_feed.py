"""FeedMixin – conversation card creation, scroll management and speaking highlights."""

from __future__ import annotations

import time
import tkinter as tk
from typing import Any

from app_constants import (
    ACCENT,
    ACCENT_ALT,
    APP_BG,
    BOT_BUBBLE,
    ERROR,
    PANEL_ALT,
    PANEL_LINE,
    TEXT_MAIN,
    TEXT_MUTED,
    TEXT_SOFT,
    USER_BUBBLE,
)


class FeedMixin:
    """Mixin providing the conversation feed: cards, scroll and speaking state.

    Expects the host class to have:
        feed_frame, feed_canvas, feed_window,
        empty_state, auto_scroll_enabled,
        cards, ready_cards, next_display_request_id,
        current_speaking_request_id, showcase_request_id,
        chat_window, chat_card_frame, chat_meta_label,
        chat_prompt_label, chat_reply_title_label,
        chat_reply_label, chat_queue_frame,
        avatar_prompt_label, avatar_reply_label,
        root
    """

    # ── Empty-state placeholder ───────────────────────────────────────────────

    def _build_feed_empty_state(self) -> None:
        self.empty_state = tk.Frame(
            self.feed_frame, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        self.empty_state.pack(fill="x", pady=(0, 12))
        tk.Label(
            self.empty_state, text="Feed is ready",
            bg=PANEL_ALT, fg=TEXT_MAIN, font=("Segoe UI Semibold", 15),
        ).pack(anchor="w", padx=16, pady=(16, 4))
        tk.Label(
            self.empty_state,
            text='Connect to a live or send a manual test like `!merhaba` to create the first conversation card.',
            bg=PANEL_ALT, fg=TEXT_MUTED, justify="left", wraplength=760, font=("Segoe UI", 10),
        ).pack(anchor="w", padx=16, pady=(0, 16))

    # ── Card creation ─────────────────────────────────────────────────────────

    def _append_card(self, item: Any) -> None:
        if self.empty_state is not None and self.empty_state.winfo_exists():
            self.empty_state.destroy()

        card = tk.Frame(
            self.feed_frame, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        card.pack(fill="x", pady=(0, 12), side="top")
        item.card_frame = card

        header = tk.Frame(card, bg=PANEL_ALT)
        header.pack(fill="x", padx=16, pady=(14, 8))

        if item.source.startswith("voice_"):
            source_label, badge_color = "VOICE", "#b45309"
        elif item.source == "ambient":
            source_label, badge_color = "STREAM", "#7c3aed"
        elif item.source == "returning_gifter":
            source_label, badge_color = "RETURN", "#d97706"
        elif item.source == "gift":
            source_label, badge_color = "GIFT", "#f59e0b"
        elif item.source == "live":
            source_label, badge_color = "LIVE", ACCENT
        else:
            source_label, badge_color = "TEST", "#14b8a6"
        tk.Label(
            header, text=source_label, bg=badge_color, fg="white",
            padx=8, pady=4, font=("Segoe UI Semibold", 9),
        ).pack(side="left")

        item.meta_label = tk.Label(
            header,
            text=f"{item.user_label} at {item.prompt_time}",
            bg=PANEL_ALT, fg=TEXT_SOFT, font=("Segoe UI", 10),
        )
        item.meta_label.pack(side="left", padx=(10, 0))

        user_bubble = tk.Frame(card, bg=USER_BUBBLE)
        user_bubble.pack(fill="x", padx=16, pady=(0, 8))
        item.user_bubble = user_bubble
        tk.Label(
            user_bubble, text=f'{item.user_label} said',
            bg=USER_BUBBLE, fg="#8fc9ff", font=("Segoe UI Semibold", 10),
        ).pack(anchor="w", padx=14, pady=(12, 4))
        item.prompt_label = tk.Label(
            user_bubble, text=f'"{item.raw_message}"',
            bg=USER_BUBBLE, fg=TEXT_MAIN, justify="left",
            wraplength=self._bubble_wraplength(), font=("Segoe UI", 12),
        )
        item.prompt_label.pack(anchor="w", padx=14, pady=(0, 12))

        bot_bubble = tk.Frame(card, bg=BOT_BUBBLE)
        bot_bubble.pack(fill="x", padx=16, pady=(0, 16))
        item.bot_bubble = bot_bubble
        item.reply_title_label = tk.Label(
            bot_bubble, text="AI host is thinking", bg=BOT_BUBBLE, fg="#e9bcff",
            font=("Segoe UI Semibold", 10),
        )
        item.reply_title_label.pack(anchor="w", padx=14, pady=(12, 4))
        item.reply_label = tk.Label(
            bot_bubble, text="Thinking...",
            bg=BOT_BUBBLE, fg=TEXT_MUTED, justify="left",
            wraplength=self._bubble_wraplength(), font=("Segoe UI", 12),
        )
        item.reply_label.pack(anchor="w", padx=14, pady=(0, 12))

        self.root.after_idle(self._scroll_to_latest_if_enabled)

    # ── Card flushing (in-order display) ─────────────────────────────────────

    def _flush_ready_cards(self) -> None:
        while True:
            item = self.ready_cards.get(self.next_display_request_id)
            if item is None:
                break
            if item.status == "skipped":
                self.ready_cards.pop(self.next_display_request_id, None)
                self.next_display_request_id += 1
                continue
            if item.card_frame is None:
                self._append_card(item)
            if item.reply_label is not None:
                item.reply_label.config(
                    text=item.reply,
                    fg=ERROR if item.status == "error" else TEXT_MAIN,
                )
            if item.reply_title_label is not None:
                item.reply_title_label.config(
                    text="AI host error" if item.status == "error" else "AI host replied"
                )
            if item.meta_label is not None:
                suffix = "failed" if item.status == "error" else f"answered at {item.reply_time}"
                item.meta_label.config(
                    text=f"{item.user_label} at {item.prompt_time} | {suffix}"
                )
            self.ready_cards.pop(self.next_display_request_id, None)
            self.showcase_request_id = item.request_id
            self._update_chat_window(item, speaking=False)
            self.next_display_request_id += 1
        self._update_card_wraplengths()

    # ── Wraplength helpers ────────────────────────────────────────────────────

    def _bubble_wraplength(self) -> int:
        width = self.feed_canvas.winfo_width()
        if width <= 1:
            return 760
        return max(420, width - 140)

    def _update_card_wraplengths(self) -> None:
        wraplength = self._bubble_wraplength()
        for item in self.cards.values():
            if item.prompt_label is not None:
                item.prompt_label.config(wraplength=wraplength)
            if item.reply_label is not None:
                item.reply_label.config(wraplength=wraplength)

    # ── Speaking highlight ────────────────────────────────────────────────────

    def _mark_speaking(self, request_id: int) -> None:
        previous_id = self.current_speaking_request_id
        if previous_id is not None and previous_id != request_id:
            self._apply_card_speaking_style(previous_id, speaking=False)
        self.current_speaking_request_id = request_id
        self._apply_card_speaking_style(request_id, speaking=True)
        self._scroll_to_card(request_id)
        item = self.cards.get(request_id)
        if item is not None:
            self.showcase_request_id = request_id
            self._update_chat_window(item, speaking=True)
            self._update_avatar_text(item)

    def _apply_card_speaking_style(self, request_id: int, speaking: bool) -> None:
        item = self.cards.get(request_id)
        if item is None or item.card_frame is None:
            return
        card_bg      = "#1b304d" if speaking else PANEL_ALT
        bot_bg       = "#3a2458" if speaking else BOT_BUBBLE
        bot_title_fg = "#ffd166" if speaking else "#e9bcff"
        meta_fg      = ACCENT_ALT if speaking else TEXT_SOFT
        item.card_frame.config(
            bg=card_bg,
            highlightbackground=ACCENT_ALT if speaking else PANEL_LINE,
            highlightthickness=2 if speaking else 1,
        )
        if item.user_bubble       is not None: item.user_bubble.config(bg=USER_BUBBLE)
        if item.bot_bubble        is not None: item.bot_bubble.config(bg=bot_bg)
        if item.reply_title_label is not None:
            item.reply_title_label.config(
                bg=bot_bg, fg=bot_title_fg,
                text="AI host speaking" if speaking else "AI host replied",
            )
        if item.reply_label       is not None: item.reply_label.config(bg=bot_bg)
        if item.meta_label        is not None: item.meta_label.config(bg=card_bg, fg=meta_fg)

    def _reveal_reply_after_voice(self, request_id: int) -> None:
        item = self.cards.get(request_id)
        if item is None or item.status == "error":
            return
        if self.current_speaking_request_id == request_id:
            self._apply_card_speaking_style(request_id, speaking=False)
            self.current_speaking_request_id = None
        item.status = "done"
        item.reveal_after_voice = False
        if item.reply_label is not None:
            item.reply_label.config(text=item.reply, fg=TEXT_MAIN)
        if item.meta_label is not None:
            item.meta_label.config(
                text=f"{item.user_label} at {item.prompt_time} | answered at {item.reply_time}"
            )
        self._update_stats()
        self._scroll_to_latest_if_enabled()
        self.showcase_request_id = request_id
        self._update_chat_window(item, speaking=False)

    # ── Scroll helpers ────────────────────────────────────────────────────────

    def _scroll_to_card(self, request_id: int) -> None:
        item = self.cards.get(request_id)
        if item is None or item.card_frame is None or not item.card_frame.winfo_exists():
            return
        self.feed_canvas.update_idletasks()
        card_y         = item.card_frame.winfo_y()
        content_height = max(self.feed_frame.winfo_height(), 1)
        canvas_height  = max(self.feed_canvas.winfo_height(), 1)
        if content_height <= canvas_height:
            self.feed_canvas.yview_moveto(1.0)
        else:
            fraction = max(0.0, min(card_y / max(content_height - canvas_height, 1), 1.0))
            self.feed_canvas.yview_moveto(fraction)
        self.auto_scroll_enabled = True

    def _refresh_feed_scroll(self, _event: "tk.Event | None" = None) -> None:
        self.feed_canvas.configure(scrollregion=self.feed_canvas.bbox("all"))
        self._scroll_to_latest_if_enabled()

    def _resize_feed_window(self, event: "tk.Event") -> None:
        self.feed_canvas.itemconfig(self.feed_window, width=event.width)
        self._update_card_wraplengths()

    def _on_mousewheel(self, event: "tk.Event") -> None:
        if not self.feed_canvas.winfo_exists():
            return
        self.feed_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self._update_auto_scroll_state()

    def _on_scrollbar(self, *args: str) -> None:
        self.feed_canvas.yview(*args)
        self._update_auto_scroll_state()

    def _scroll_to_latest_if_enabled(self) -> None:
        if not self.auto_scroll_enabled or not self.feed_canvas.winfo_exists():
            return
        self.feed_canvas.yview_moveto(1.0)

    def _update_auto_scroll_state(self) -> None:
        if not self.feed_canvas.winfo_exists():
            return
        _first, last = self.feed_canvas.yview()
        self.auto_scroll_enabled = last >= 0.995

    # ── Chat-window content sync ──────────────────────────────────────────────

    def _update_chat_window(self, item: Any, speaking: bool) -> None:
        if self.chat_window is None or not self.chat_window.winfo_exists():
            return
        card_bg     = "#1b304d" if speaking else PANEL_ALT
        bot_bg      = "#3a2458" if speaking else BOT_BUBBLE
        reply_title = "AI host speaking" if speaking else "AI host replied"
        if self.chat_card_frame is not None:
            self.chat_card_frame.config(
                bg=card_bg,
                highlightbackground=ACCENT_ALT if speaking else PANEL_LINE,
                highlightthickness=2 if speaking else 1,
            )
        if self.chat_meta_label is not None:
            self.chat_meta_label.config(
                bg=card_bg,
                fg=ACCENT_ALT if speaking else TEXT_SOFT,
                text=(
                    f"{item.user_label} at {item.prompt_time}"
                    + (" | speaking now" if speaking else f" | answered at {item.reply_time}")
                ),
            )
        if self.chat_prompt_label is not None:
            self.chat_prompt_label.config(text=f'"{item.raw_message}"', wraplength=300)
        if self.chat_reply_title_label is not None:
            self.chat_reply_title_label.config(
                text=reply_title, bg=bot_bg,
                fg="#ffd166" if speaking else "#e9bcff",
            )
        if self.chat_reply_label is not None:
            self.chat_reply_label.config(text=item.reply, bg=bot_bg, wraplength=300)
        self._update_chat_queue_preview(item.request_id)

    def _update_chat_queue_preview(self, showcase_request_id: int) -> None:
        if self.chat_queue_frame is None or not self.chat_queue_frame.winfo_exists():
            return
        for child in self.chat_queue_frame.winfo_children():
            child.destroy()
        candidates = [
            card for request_id, card in sorted(self.cards.items(), reverse=True)
            if request_id != showcase_request_id and card.status == "done"
        ][:3]
        if not candidates:
            tk.Label(
                self.chat_queue_frame,
                text="Other answered messages will appear here.",
                bg=APP_BG, fg=TEXT_MUTED, font=("Segoe UI", 9),
                wraplength=340, justify="left",
            ).pack(anchor="w")
            return
        for card in candidates:
            preview = tk.Frame(
                self.chat_queue_frame, bg="#0f1b2d",
                highlightthickness=1, highlightbackground=PANEL_LINE,
            )
            preview.pack(fill="x", pady=(0, 8))
            tk.Label(preview, text=f"{card.user_label}", bg="#0f1b2d",
                     fg=TEXT_SOFT, font=("Segoe UI Semibold", 9)).pack(
                anchor="w", padx=10, pady=(8, 2)
            )
            tk.Label(preview, text=f'"{card.raw_message}"', bg="#0f1b2d",
                     fg=TEXT_MUTED, font=("Segoe UI", 9), wraplength=320,
                     justify="left").pack(anchor="w", padx=10)
            tk.Label(preview, text=card.reply, bg="#0f1b2d",
                     fg=TEXT_MAIN, font=("Segoe UI", 9), wraplength=320,
                     justify="left").pack(anchor="w", padx=10, pady=(4, 8))
