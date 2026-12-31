"""UiBuilderMixin – main window layout: background, sidebar and feed panel."""

from __future__ import annotations

import tkinter as tk

from app_constants import (
    ACCENT,
    ACCENT_ALT,
    APP_BG,
    BUTTON_ACTIVE,
    BUTTON_BG,
    INPUT_BG,
    PANEL_ALT,
    PANEL_BG,
    PANEL_LINE,
    TEXT_MAIN,
    TEXT_MUTED,
    TEXT_SOFT,
    WINDOW_WIDTH,
)


class UiBuilderMixin:
    """Mixin providing the main-window layout.

    Expects the host class to have all the Tk variable attributes created in
    __init__ (handle_var, model_var, tts_enabled, voice_available, etc.).
    """

    def _build_ui(self) -> None:
        self._draw_background()

        shell = tk.Frame(self.root, bg=APP_BG)
        shell.pack(fill="both", expand=True, padx=18, pady=18)
        shell.grid_columnconfigure(0, weight=0, minsize=320)
        shell.grid_columnconfigure(1, weight=1)
        shell.grid_rowconfigure(0, weight=1)

        self.sidebar = tk.Frame(
            shell, bg=PANEL_BG, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        self.content = tk.Frame(
            shell, bg=PANEL_BG, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(2, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self._build_sidebar()
        self._build_feed()

    def _draw_background(self) -> None:
        bg_canvas = tk.Canvas(self.root, bg=APP_BG, highlightthickness=0)
        bg_canvas.place(relx=0, rely=0, relwidth=1, relheight=1)
        for idx in range(18):
            color = "#091629" if idx % 2 == 0 else "#081321"
            y1 = idx * 60
            bg_canvas.create_rectangle(0, y1, WINDOW_WIDTH * 2, y1 + 60, fill=color, outline="")
        bg_canvas.create_oval(-120, -160,  420,  320, fill="#102541", outline="")
        bg_canvas.create_oval(760,   60, 1380,  640, fill="#1a2342", outline="")
        bg_canvas.create_oval(860,  520, 1520, 1160, fill="#102c38", outline="")

    def _build_sidebar(self) -> None:
        tk.Label(self.sidebar, text="Live AI Host", bg=PANEL_BG, fg=TEXT_MAIN,
                 font=("Segoe UI Semibold", 22)).pack(anchor="w", padx=18, pady=(18, 2))
        tk.Label(self.sidebar,
                 text="Start a message with ! to talk to the host. Repeat messages are filtered.",
                 bg=PANEL_BG, fg=TEXT_MUTED, justify="left", wraplength=270,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=18, pady=(0, 16))

        self._section_label("Live Connection")
        self._labeled_entry(self.sidebar, "TikTok ID",     self.handle_var)
        self._labeled_entry(self.sidebar, "Ollama model",  self.model_var)

        button_row = tk.Frame(self.sidebar, bg=PANEL_BG)
        button_row.pack(fill="x", padx=18, pady=(4, 8))

        self.connect_button = tk.Button(
            button_row, text="Connect Live", command=self._connect_live,
            bg=BUTTON_BG, fg="white", activebackground=BUTTON_ACTIVE, activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=14, pady=10,
        )
        self.connect_button.pack(side="left")

        tk.Button(
            button_row, text="Clear Feed", command=self._clear_feed,
            bg=PANEL_ALT, fg=TEXT_MAIN, activebackground="#1b3151", activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left", padx=(10, 0))

        self.tts_button = tk.Button(
            button_row,
            text="Voice ON" if self.tts_enabled else "Voice OFF",
            command=self._toggle_tts,
            bg="#0f766e" if self.tts_enabled else PANEL_ALT,
            fg="white" if self.tts_enabled else TEXT_MAIN,
            activebackground="#115e59" if self.tts_enabled else "#1b3151",
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
            state="normal" if self.voice_available else "disabled",
        )
        self.tts_button.pack(side="left", padx=(10, 0))

        self.web_button = tk.Button(
            button_row,
            text="Web ON" if self.web_search_enabled else "Web OFF",
            command=self._toggle_web_search,
            bg="#1d4ed8" if self.web_search_enabled else PANEL_ALT,
            fg="white" if self.web_search_enabled else TEXT_MAIN,
            activebackground="#1e40af" if self.web_search_enabled else "#1b3151",
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
        )
        self.web_button.pack(side="left", padx=(10, 0))

        tk.Button(
            button_row, textvariable=self.chat_window_button_var,
            command=self._toggle_chat_window,
            bg="#7c3aed", fg="white", activebackground="#6d28d9", activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left", padx=(10, 0))

        tk.Button(
            button_row, textvariable=self.avatar_window_button_var,
            command=self._toggle_avatar_window,
            bg="#0f766e", fg="white", activebackground="#115e59", activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left", padx=(10, 0))

        settings_row = tk.Frame(self.sidebar, bg=PANEL_BG)
        settings_row.pack(fill="x", padx=18, pady=(0, 8))
        tk.Button(
            settings_row, text="Voice Settings", command=self._open_voice_settings,
            bg="#234061", fg="white", activebackground="#2c537e", activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left")
        tk.Button(
            settings_row, text="Save Prefs", command=self._save_settings,
            bg="#1f3a5a", fg="white", activebackground="#2b4f78", activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left", padx=(10, 0))

        conversation_row = tk.Frame(self.sidebar, bg=PANEL_BG)
        conversation_row.pack(fill="x", padx=18, pady=(0, 8))
        self.conversation_button = tk.Button(
            conversation_row,
            textvariable=self.conversation_button_var,
            command=self._toggle_conversation_mode,
            bg="#234061", fg="white", activebackground="#2c537e",
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
        )
        self.conversation_button.pack(side="left")
        tk.Button(
            conversation_row, text="Input Devices",
            command=self._open_conversation_settings,
            bg="#1f3a5a", fg="white", activebackground="#2b4f78",
            activeforeground="white", relief="flat",
            font=("Segoe UI Semibold", 10), padx=14, pady=10,
        ).pack(side="left", padx=(10, 0))

        for label, var in [
            ("Connection",  self.connection_status_var),
            ("Live status", self.live_status_var),
            ("Handled",     self.stats_var),
            ("Queue",       self.pending_var),
            ("Voice",       self.tts_status_var),
            ("Voice mode",  self.voice_mode_var),
            ("Web",         self.web_status_var),
        ]:
            self._stat_chip(label, var)

        tips_frame = tk.Frame(
            self.sidebar, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        tips_frame.pack(fill="x", padx=18, pady=(2, 18))
        tk.Label(tips_frame, text="Prompt Format", bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 11)).pack(anchor="w", padx=12, pady=(10, 6))
        tk.Label(tips_frame,
                 text='Manual test is now in the main panel.\nModel input is shaped like: userx said "mesaj".',
                 bg=PANEL_ALT, fg=TEXT_SOFT, justify="left", wraplength=250,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=12, pady=(0, 12))

    def _build_feed(self) -> None:
        top = tk.Frame(self.content, bg=PANEL_BG)
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 10))
        top.grid_columnconfigure(0, weight=1)
        tk.Label(top, text="Viewer Prompts and AI Replies", bg=PANEL_BG, fg=TEXT_MAIN,
                 font=("Segoe UI Semibold", 20)).grid(row=0, column=0, sticky="w")
        tk.Label(top,
                 text="The feed only shows handled ! messages. Newest items appear at the bottom.",
                 bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 10)).grid(
            row=1, column=0, sticky="w", pady=(2, 0)
        )

        composer = tk.Frame(
            self.content, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        composer.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 12))
        composer.grid_columnconfigure(1, weight=0)
        composer.grid_columnconfigure(3, weight=1)

        tk.Label(composer, text="Manual test", bg=PANEL_ALT, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 12)).grid(
            row=0, column=0, sticky="w", padx=(16, 10), pady=(14, 6)
        )
        tk.Label(composer, text="Username", bg=PANEL_ALT, fg=TEXT_SOFT,
                 font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w", padx=(16, 8), pady=(0, 14))
        self.manual_name_entry = tk.Entry(
            composer, textvariable=self.manual_name_var,
            bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
            relief="flat", highlightthickness=1, highlightbackground=PANEL_LINE,
            highlightcolor=ACCENT, font=("Segoe UI", 11), width=18,
        )
        self.manual_name_entry.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=(0, 14), ipady=9)
        tk.Label(composer, text="Message", bg=PANEL_ALT, fg=TEXT_SOFT,
                 font=("Segoe UI", 9)).grid(row=1, column=2, sticky="w", padx=(0, 8), pady=(0, 14))
        self.manual_message_entry = tk.Entry(
            composer, textvariable=self.manual_message_var,
            bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
            relief="flat", highlightthickness=1, highlightbackground=PANEL_LINE,
            highlightcolor=ACCENT, font=("Segoe UI", 11),
        )
        self.manual_message_entry.grid(
            row=1, column=3, sticky="ew", padx=(0, 12), pady=(0, 14), ipady=9
        )
        self.manual_message_entry.bind("<Return>", lambda _e: self._submit_manual_message())
        tk.Button(
            composer, text="Send Test", command=self._submit_manual_message,
            bg="#14b8a6", fg="#f8fffe", activebackground="#0f9f90", activeforeground="white",
            relief="flat", font=("Segoe UI Semibold", 10), padx=16, pady=10,
        ).grid(row=1, column=4, sticky="e", padx=(0, 16), pady=(0, 14))

        feed_shell = tk.Frame(self.content, bg=PANEL_BG)
        feed_shell.grid(row=2, column=0, sticky="nsew", padx=18, pady=(0, 18))
        feed_shell.grid_rowconfigure(0, weight=1)
        feed_shell.grid_columnconfigure(0, weight=1)

        self.feed_canvas = tk.Canvas(feed_shell, bg=PANEL_BG, highlightthickness=0)
        self.feed_canvas.grid(row=0, column=0, sticky="nsew")

        feed_scroll = tk.Scrollbar(feed_shell, orient="vertical", command=self._on_scrollbar)
        feed_scroll.grid(row=0, column=1, sticky="ns")
        self.feed_canvas.configure(yscrollcommand=feed_scroll.set)

        self.feed_frame  = tk.Frame(self.feed_canvas, bg=PANEL_BG)
        self.feed_window = self.feed_canvas.create_window((0, 0), window=self.feed_frame, anchor="nw")
        self.feed_frame.bind("<Configure>", self._refresh_feed_scroll)
        self.feed_canvas.bind("<Configure>", self._resize_feed_window)
        self.feed_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        self._build_feed_empty_state()

    # ── Sidebar helpers ───────────────────────────────────────────────────────

    def _section_label(self, text: str) -> None:
        tk.Label(self.sidebar, text=text, bg=PANEL_BG, fg=ACCENT_ALT,
                 font=("Segoe UI Semibold", 12)).pack(anchor="w", padx=18, pady=(2, 8))

    def _labeled_entry(self, parent: tk.Widget, label: str, variable: tk.StringVar) -> tk.Entry:
        wrapper = tk.Frame(parent, bg=PANEL_BG)
        wrapper.pack(fill="x", padx=18, pady=(0, 10))
        tk.Label(wrapper, text=label, bg=PANEL_BG, fg=TEXT_SOFT,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 4))
        entry = tk.Entry(
            wrapper, textvariable=variable,
            bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
            relief="flat", highlightthickness=1, highlightbackground=PANEL_LINE,
            highlightcolor=ACCENT, font=("Segoe UI", 11),
        )
        entry.pack(fill="x", ipady=9)
        return entry

    def _stat_chip(self, label: str, value_var: tk.StringVar) -> None:
        chip = tk.Frame(
            self.sidebar, bg=PANEL_ALT, highlightthickness=1, highlightbackground=PANEL_LINE
        )
        chip.pack(fill="x", padx=18, pady=(0, 8))
        tk.Label(chip, text=label, bg=PANEL_ALT, fg=TEXT_MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(10, 2))
        tk.Label(chip, textvariable=value_var, bg=PANEL_ALT, fg=TEXT_MAIN,
                 font=("Segoe UI Semibold", 11)).pack(anchor="w", padx=12, pady=(0, 10))
