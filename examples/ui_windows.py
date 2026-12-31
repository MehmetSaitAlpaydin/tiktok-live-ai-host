"""WindowsMixin – Chat window, Avatar window, and Voice Settings window management."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from app_constants import (
    ACCENT,
    ACCENT_ALT,
    APP_BG,
    AVATAR_WINDOW_HEIGHT,
    AVATAR_WINDOW_WIDTH,
    BOT_BUBBLE,
    BUTTON_ACTIVE,
    BUTTON_BG,
    CHAT_WINDOW_HEIGHT,
    CHAT_WINDOW_WIDTH,
    HOST_NAME,
    INPUT_BG,
    PANEL_ALT,
    PANEL_BG,
    PANEL_LINE,
    TEXT_MAIN,
    TEXT_MUTED,
    TEXT_SOFT,
    USER_BUBBLE,
    XTTS_AVAILABLE,
)


class WindowsMixin:
    """Mixin for all secondary Toplevel windows.

    Expects the host class to have:
        root, chat_window, avatar_window, voice_settings_window,
        chat_card_frame, chat_meta_label, chat_prompt_label,
        chat_reply_title_label, chat_reply_label, chat_instruction_label,
        chat_queue_frame, chat_window_button_var, avatar_window_button_var,
        avatar_canvas, avatar_prompt_label, avatar_reply_label,
        avatar_photo, avatar_anim_job,
        voice_mode_choice_var, xtts_temperature_var, xtts_top_p_var,
        xtts_top_k_var, xtts_repetition_penalty_var, xtts_length_penalty_var,
        xtts_speed_var, xtts_pitch_var
    """

    # ── Chat window ───────────────────────────────────────────────────────────

    def _ensure_chat_window(self) -> None:
        if self.chat_window is not None and self.chat_window.winfo_exists():
            return

        self.chat_window = tk.Toplevel(self.root)
        self.chat_window.title("TikTok LIVE Chat Window")
        self.chat_window.geometry(f"{CHAT_WINDOW_WIDTH}x{CHAT_WINDOW_HEIGHT}+1320+80")
        self.chat_window.minsize(360, 640)
        self.chat_window.configure(bg=APP_BG)
        self.chat_window.protocol("WM_DELETE_WINDOW", self._close_chat_window)

        shell = tk.Frame(self.chat_window, bg=APP_BG)
        shell.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(shell, text="Live Chat Focus", bg=APP_BG, fg=TEXT_MAIN,
                 font=("Segoe UI Semibold", 18)).pack(anchor="center", pady=(0, 10))
        tk.Label(shell,
                 text="The currently answered message stays centered here for stream.",
                 bg=APP_BG, fg=TEXT_MUTED, font=("Segoe UI", 9),
                 wraplength=350, justify="center").pack(anchor="center", pady=(0, 14))

        self.chat_instruction_label = tk.Label(
            shell,
            text="Bana soru sormak icin ! ile baslayan bir cumle yazin",
            bg="#102541", fg=ACCENT_ALT, font=("Segoe UI Semibold", 10),
            wraplength=350, justify="center", padx=12, pady=10,
        )
        self.chat_instruction_label.pack(fill="x", pady=(0, 12))

        stage = tk.Frame(shell, bg=APP_BG)
        stage.pack(fill="both", expand=True)
        stage.pack_propagate(False)

        center_wrap = tk.Frame(stage, bg=APP_BG)
        center_wrap.place(relx=0.5, rely=0.5, anchor="center", relwidth=1.0)

        self.chat_card_frame = tk.Frame(
            center_wrap, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        self.chat_card_frame.pack(fill="x", padx=8)

        self.chat_meta_label = tk.Label(
            self.chat_card_frame,
            text="Waiting for first answered message",
            bg=PANEL_ALT, fg=TEXT_SOFT, font=("Segoe UI", 10),
            justify="center", wraplength=320,
        )
        self.chat_meta_label.pack(fill="x", padx=14, pady=(14, 10))

        prompt_wrap = tk.Frame(self.chat_card_frame, bg=USER_BUBBLE)
        prompt_wrap.pack(fill="x", padx=14, pady=(0, 10))
        tk.Label(prompt_wrap, text="Viewer said", bg=USER_BUBBLE, fg="#8fc9ff",
                 font=("Segoe UI Semibold", 10)).pack(anchor="w", padx=12, pady=(12, 4))
        self.chat_prompt_label = tk.Label(
            prompt_wrap, text="Waiting...",
            bg=USER_BUBBLE, fg=TEXT_MAIN, font=("Segoe UI", 12),
            justify="left", wraplength=300,
        )
        self.chat_prompt_label.pack(anchor="w", padx=12, pady=(0, 12))

        reply_wrap = tk.Frame(self.chat_card_frame, bg=BOT_BUBBLE)
        reply_wrap.pack(fill="x", padx=14, pady=(0, 14))
        self.chat_reply_title_label = tk.Label(
            reply_wrap, text="AI host replied",
            bg=BOT_BUBBLE, fg="#e9bcff", font=("Segoe UI Semibold", 10),
        )
        self.chat_reply_title_label.pack(anchor="w", padx=12, pady=(12, 4))
        self.chat_reply_label = tk.Label(
            reply_wrap, text="No answered message yet",
            bg=BOT_BUBBLE, fg=TEXT_MAIN, font=("Segoe UI", 12),
            justify="left", wraplength=300,
        )
        self.chat_reply_label.pack(anchor="w", padx=12, pady=(0, 12))

        tk.Label(shell, text="Other answered messages", bg=APP_BG, fg=TEXT_SOFT,
                 font=("Segoe UI Semibold", 10)).pack(anchor="w", pady=(12, 8))
        self.chat_queue_frame = tk.Frame(shell, bg=APP_BG)
        self.chat_queue_frame.pack(fill="x")

        self.chat_window_button_var.set("Chat Window ON")

    def _toggle_chat_window(self) -> None:
        if self.chat_window is not None and self.chat_window.winfo_exists():
            self._close_chat_window()
            return
        self._ensure_chat_window()
        if self.showcase_request_id is not None:
            item = self.cards.get(self.showcase_request_id)
            if item is not None:
                self._update_chat_window(
                    item,
                    speaking=self.current_speaking_request_id == item.request_id,
                )

    def _close_chat_window(self) -> None:
        if self.chat_window is not None and self.chat_window.winfo_exists():
            self.chat_window.destroy()
        self.chat_window             = None
        self.chat_card_frame         = None
        self.chat_meta_label         = None
        self.chat_prompt_label       = None
        self.chat_reply_title_label  = None
        self.chat_reply_label        = None
        self.chat_instruction_label  = None
        self.chat_queue_frame        = None
        self.chat_window_button_var.set("Chat Window OFF")

    # ── Avatar window ─────────────────────────────────────────────────────────

    def _ensure_avatar_window(self) -> None:
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            return

        self.avatar_window = tk.Toplevel(self.root)
        self.avatar_window.title(f"{HOST_NAME} | Avatar")
        self.avatar_window.geometry(f"{AVATAR_WINDOW_WIDTH}x{AVATAR_WINDOW_HEIGHT}+1760+80")
        self.avatar_window.minsize(360, 560)
        self.avatar_window.configure(bg=APP_BG)
        self.avatar_window.protocol("WM_DELETE_WINDOW", self._close_avatar_window)

        shell = tk.Frame(self.avatar_window, bg=APP_BG)
        shell.pack(fill="both", expand=True, padx=14, pady=14)

        top_panel = tk.Frame(shell, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE)
        top_panel.pack(fill="x", pady=(0, 10))

        self.avatar_prompt_label = tk.Label(
            top_panel, text="Waiting for voice reply...", bg=PANEL_ALT, fg=TEXT_SOFT,
            font=("Segoe UI Semibold", 10), justify="left", wraplength=410,
        )
        self.avatar_prompt_label.pack(anchor="w", padx=12, pady=(10, 6))

        self.avatar_reply_label = tk.Label(
            top_panel, text="", bg=PANEL_ALT, fg=TEXT_MAIN,
            font=("Segoe UI", 10), justify="left", wraplength=410,
        )
        self.avatar_reply_label.pack(anchor="w", padx=12, pady=(0, 10))

        self.avatar_canvas = tk.Canvas(
            shell,
            width=AVATAR_WINDOW_WIDTH - 28,
            height=AVATAR_WINDOW_HEIGHT - 120,
            bg="#081321",
            highlightthickness=1,
            highlightbackground=PANEL_LINE,
        )
        self.avatar_canvas.pack(fill="both", expand=True)

        self._load_avatar_source_image()
        self._render_avatar_frame(speaking=False)
        self._schedule_avatar_animation()
        self.avatar_window_button_var.set("Avatar ON")

    def _toggle_avatar_window(self) -> None:
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            self._close_avatar_window()
            return
        self._ensure_avatar_window()

    def _close_avatar_window(self) -> None:
        if self.avatar_anim_job is not None and self.root.winfo_exists():
            try:
                self.root.after_cancel(self.avatar_anim_job)
            except Exception:
                pass
        self.avatar_anim_job = None
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            self.avatar_window.destroy()
        self.avatar_window        = None
        self.avatar_canvas        = None
        self.avatar_prompt_label  = None
        self.avatar_reply_label   = None
        self.avatar_photo         = None
        self.avatar_window_button_var.set("Avatar OFF")

    # ── Spoken-conversation input window ─────────────────────────────────────

    def _open_conversation_settings(self) -> None:
        if (
            self.conversation_settings_window is not None
            and self.conversation_settings_window.winfo_exists()
        ):
            self.conversation_settings_window.lift()
            self.conversation_settings_window.focus_force()
            return

        self._refresh_conversation_devices()
        window = tk.Toplevel(self.root)
        window.title("Voice Input Devices")
        window.geometry("590x360")
        window.resizable(False, False)
        window.configure(bg=PANEL_BG)
        window.protocol("WM_DELETE_WINDOW", self._close_conversation_settings)
        self.conversation_settings_window = window

        shell = tk.Frame(window, bg=PANEL_BG)
        shell.pack(fill="both", expand=True, padx=18, pady=18)
        tk.Label(
            shell, text="Voice Conversation Input", bg=PANEL_BG, fg=TEXT_MAIN,
            font=("Segoe UI Semibold", 19),
        ).pack(anchor="w")
        tk.Label(
            shell,
            text="Microphone is your voice. Speaker loopback captures guests and PK audio.",
            bg=PANEL_BG, fg=TEXT_MUTED, justify="left", wraplength=540,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(4, 16))

        panel = tk.Frame(
            shell, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        panel.pack(fill="x")

        tk.Label(panel, text="Microphone", bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 10)).pack(anchor="w", padx=14, pady=(14, 5))
        mic_combo = ttk.Combobox(
            panel,
            textvariable=self.conversation_mic_var,
            values=[self._device_display(info) for info in self.conversation_mic_choices],
            state="readonly",
            font=("Segoe UI", 10),
        )
        mic_combo.pack(fill="x", padx=14)

        tk.Label(panel, text="Speaker / guest audio", bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 10)).pack(anchor="w", padx=14, pady=(14, 5))
        speaker_combo = ttk.Combobox(
            panel,
            textvariable=self.conversation_speaker_var,
            values=[self._device_display(info) for info in self.conversation_speaker_choices],
            state="readonly",
            font=("Segoe UI", 10),
        )
        speaker_combo.pack(fill="x", padx=14, pady=(0, 14))

        def refresh_devices() -> None:
            self._refresh_conversation_devices()
            mic_combo.configure(
                values=[self._device_display(info) for info in self.conversation_mic_choices]
            )
            speaker_combo.configure(
                values=[self._device_display(info) for info in self.conversation_speaker_choices]
            )

        buttons = tk.Frame(shell, bg=PANEL_BG)
        buttons.pack(fill="x", pady=(14, 0))
        tk.Button(
            buttons, text="Apply Devices", command=self._apply_conversation_devices,
            bg=BUTTON_BG, fg="white", activebackground=BUTTON_ACTIVE,
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left")
        tk.Button(
            buttons, text="Refresh List", command=refresh_devices,
            bg="#234061", fg="white", activebackground="#2c537e",
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left", padx=(10, 0))
        tk.Button(
            buttons, textvariable=self.conversation_button_var,
            command=self._toggle_conversation_mode,
            bg="#b45309", fg="white", activebackground="#92400e",
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="right")

    def _close_conversation_settings(self) -> None:
        if (
            self.conversation_settings_window is not None
            and self.conversation_settings_window.winfo_exists()
        ):
            self.conversation_settings_window.destroy()
        self.conversation_settings_window = None

    # ── Voice Settings window ─────────────────────────────────────────────────

    def _open_voice_settings(self) -> None:
        if self.voice_settings_window is not None and self.voice_settings_window.winfo_exists():
            self.voice_settings_window.lift()
            self.voice_settings_window.focus_force()
            return

        window = tk.Toplevel(self.root)
        window.title("Voice Settings")
        window.geometry("520x560+1420+120")
        window.minsize(460, 500)
        window.configure(bg=PANEL_BG)
        window.protocol("WM_DELETE_WINDOW", self._close_voice_settings_window)
        self.voice_settings_window = window

        shell = tk.Frame(window, bg=PANEL_BG)
        shell.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(shell, text="Voice Settings", bg=PANEL_BG, fg=TEXT_MAIN,
                 font=("Segoe UI Semibold", 20)).pack(anchor="w", pady=(0, 4))
        tk.Label(shell,
                 text="Compare the default voice, Ajdar XTTS, and both trained Applio RVC models.",
                 bg=PANEL_BG, fg=TEXT_MUTED, wraplength=470, justify="left",
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 14))

        panel = tk.Frame(shell, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE)
        panel.pack(fill="both", expand=True)

        mode_row = tk.Frame(panel, bg=PANEL_ALT)
        mode_row.pack(fill="x", padx=14, pady=(14, 10))
        tk.Label(mode_row, text="Voice mode", bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 11)).pack(anchor="w")
        mode_menu = tk.OptionMenu(
            mode_row,
            self.voice_mode_choice_var,
            "Default voice",
            "Ajdar XTTS",
            "Ajdar RVC Big 100",
            "Ajdar RVC 20m (old)",
        )
        mode_menu.config(bg="#1a3250", fg=TEXT_MAIN, activebackground="#22466f",
                         activeforeground="white", relief="flat")
        mode_menu["menu"].config(bg=INPUT_BG, fg=TEXT_MAIN)
        mode_menu.pack(anchor="w", fill="x", pady=(6, 0))

        tuning = tk.Frame(panel, bg=PANEL_ALT)
        tuning.pack(fill="x", padx=14, pady=(0, 10))
        tuning.grid_columnconfigure(0, weight=1)
        tuning.grid_columnconfigure(1, weight=1)
        self._scale_cell(tuning, 0, 0, "Temperature",       self.xtts_temperature_var,        0.05, 1.0,  0.01)
        self._scale_cell(tuning, 0, 1, "Top-p",             self.xtts_top_p_var,              0.4,  1.0,  0.01)
        self._scale_cell(tuning, 1, 0, "Top-k",             self.xtts_top_k_var,              5,    80,   1,   integer=True)
        self._scale_cell(tuning, 1, 1, "Repetition penalty",self.xtts_repetition_penalty_var, 1.0,  10.0, 0.1)
        self._scale_cell(tuning, 2, 0, "Length penalty",    self.xtts_length_penalty_var,     0.7,  1.5,  0.05)
        self._scale_cell(tuning, 2, 1, "Speed",             self.xtts_speed_var,              0.8,  1.15, 0.01)

        pitch_row = tk.Frame(panel, bg=PANEL_ALT)
        pitch_row.pack(fill="x", padx=14, pady=(0, 14))
        tk.Label(pitch_row, text="Pitch", bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 11)).pack(anchor="w")
        pitch_menu = tk.OptionMenu(pitch_row, self.xtts_pitch_var, "Low", "Normal", "High")
        pitch_menu.config(bg="#1a3250", fg=TEXT_MAIN, activebackground="#22466f",
                          activeforeground="white", relief="flat")
        pitch_menu["menu"].config(bg=INPUT_BG, fg=TEXT_MAIN)
        pitch_menu.pack(anchor="w", fill="x", pady=(6, 0))

        button_row = tk.Frame(shell, bg=PANEL_BG)
        button_row.pack(fill="x", pady=(12, 0))
        tk.Button(button_row, text="Apply Now",
                  command=lambda: self._apply_voice_settings(save=False),
                  bg=BUTTON_BG, fg="white", activebackground=BUTTON_ACTIVE,
                  activeforeground="white", relief="flat",
                  font=("Segoe UI Semibold", 10), padx=14, pady=10).pack(side="left")
        tk.Button(button_row, text="Apply + Save",
                  command=lambda: self._apply_voice_settings(save=True),
                  bg="#234061", fg="white", activebackground="#2c537e",
                  activeforeground="white", relief="flat",
                  font=("Segoe UI Semibold", 10), padx=14, pady=10).pack(side="left", padx=(10, 0))
        tk.Button(button_row, text="Test Voice",
                  command=self._test_voice_from_settings,
                  bg="#1a3250", fg="white", activebackground="#22466f",
                  activeforeground="white", relief="flat",
                  font=("Segoe UI Semibold", 10), padx=14, pady=10).pack(side="left", padx=(10, 0))

    def _close_voice_settings_window(self) -> None:
        if self.voice_settings_window is not None and self.voice_settings_window.winfo_exists():
            self.voice_settings_window.destroy()
        self.voice_settings_window = None

    def _scale_cell(
        self,
        parent: tk.Widget,
        row: int,
        col: int,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        resolution: float,
        integer: bool = False,
    ) -> None:
        """Helper: render a labelled Scale widget inside a grid cell."""
        cell = tk.Frame(parent, bg=PANEL_ALT)
        cell.grid(row=row, column=col, sticky="ew", padx=6, pady=4)
        tk.Label(cell, text=label, bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 10)).pack(anchor="w")
        scale = tk.Scale(
            cell,
            variable=variable,
            from_=from_, to=to,
            resolution=resolution,
            orient="horizontal",
            bg=PANEL_ALT, fg=TEXT_MAIN,
            troughcolor=INPUT_BG,
            highlightthickness=0,
            font=("Segoe UI", 9),
        )
        scale.pack(fill="x")
