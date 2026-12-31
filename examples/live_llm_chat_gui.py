"""TikTok LIVE local-LLM chat GUI – main entry point.

This file is intentionally thin.  All domain logic lives in dedicated mixins:

    audio_manager.py    – AudioMixin     (TTS synthesis and playback)
    avatar_animation.py – AvatarMixin    (face rendering, animation state-machine)
    llm_client.py       – LLMMixin       (Ollama inference, prompt construction)
    web_search.py       – WebSearchMixin (DuckDuckGo search)
    ui_feed.py          – FeedMixin      (conversation cards, scroll, speaking state)
    ui_windows.py       – WindowsMixin   (Chat / Avatar / Voice-Settings Toplevels)
    ui_builder.py       – UiBuilderMixin (sidebar + feed canvas layout)

Run:
    conda activate tiktoklive310
    python examples/live_llm_chat_gui.py
"""

from __future__ import annotations

import atexit
import concurrent.futures
import json
import os
import queue
import random
import re
import threading
import time
import tkinter as tk
import unicodedata
from collections import deque
from typing import Any

# ── Mixins (domain modules) ───────────────────────────────────────────────────
from stream_conversation import ChatAdmission
from audio_manager    import AudioMixin
from avatar_animation import AvatarMixin
from conversation_audio import ConversationAudioMixin
from llm_client       import LLMMixin
from stream_presence  import StreamPresenceMixin
from ui_builder       import UiBuilderMixin
from ui_feed          import FeedMixin
from ui_windows       import WindowsMixin
from web_search       import WebSearchMixin

# ── Shared constants & models ─────────────────────────────────────────────────
from app_constants import (
    ACCENT_ALT,
    APP_BG,
    BOT_BUBBLE,
    BUTTON_ACTIVE,
    BUTTON_BG,
    DEFAULT_MODEL,
    DEFAULT_UNIQUE_ID,
    EDGE_TTS_AVAILABLE,
    MAX_CONTEXT_ITEMS,
    PANEL_ALT,
    PANEL_LINE,
    POLL_MS,
    RVC_AVAILABLE,
    RVC_MODEL_AVAILABILITY,
    SETTINGS_FILE,
    TEXT_MUTED,
    TEXT_SOFT,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    XTTS_AVAILABLE,
    VIEWER_MEMORY_FILE,
)
from app_models    import ConversationItem
from tiktok_client import run_tiktok_client
from viewer_memory import ViewerMemoryStore


class LiveLLMChatGUI(
    AudioMixin,
    ConversationAudioMixin,
    AvatarMixin,
    LLMMixin,
    StreamPresenceMixin,
    WebSearchMixin,
    FeedMixin,
    WindowsMixin,
    UiBuilderMixin,
):
    """Main application class – combines all mixins into a working GUI."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("TikTok LIVE Local AI Host")
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.minsize(1080, 720)
        self.root.configure(bg=APP_BG)
        self.root.report_callback_exception = self._report_tk_error

        # ── Queues ─────────────────────────────────────────────────────────
        self.event_queue:        "queue.Queue[tuple[str, Any]]"                  = queue.Queue()
        self.model_queue:        "queue.Queue[tuple[int, str, str, float]]"      = queue.Queue()
        self.voice_model_queue:  "queue.Queue[tuple[int, str, str, float]]"      = queue.Queue()
        self.ambient_model_queue:"queue.Queue[tuple[int, str, str, float]]"      = queue.Queue()
        self.tts_queue:          "queue.Queue[tuple[int, str, dict[str, Any]]]"  = queue.Queue()
        self.synth_ready_queue:  "queue.Queue[tuple[int, str]]"                  = queue.Queue()
        self._ajdar_synth_queue: "queue.Queue[tuple[int, str, dict[str, Any]]]"  = queue.Queue()
        self.rvc_output_queue:   "queue.Queue[str]"                              = queue.Queue()
        self.conversation_capture_queue: "queue.Queue[tuple[str, bytes, int, int]]" = queue.Queue(maxsize=256)
        self.conversation_utterance_queue: "queue.Queue[tuple[int, int, str, Any, float]]" = queue.Queue(maxsize=1)

        # ── Events / locks ─────────────────────────────────────────────────
        self.model_busy        = threading.Event()
        self._tts_processing   = threading.Event()
        self.voice_synthesis_pending = threading.Event()
        self.shutdown_event    = threading.Event()
        self.rvc_worker_ready  = threading.Event()
        self.conversation_stop_event = threading.Event()
        self.conversation_turn_active = threading.Event()
        self.model_call_lock   = threading.Lock()
        self.ajdar_engine_lock = threading.Lock()
        self.rvc_process_lock  = threading.Lock()
        self.conversation_stt_lock = threading.Lock()
        self.tts_cancel_lock   = threading.Lock()

        # ── Web-search thread pool ─────────────────────────────────────────
        self._search_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="websearch"
        )
        self._search_futures: dict[int, concurrent.futures.Future] = {}

        # ── Background threads ─────────────────────────────────────────────
        self.client_thread:       threading.Thread | None = None
        self.voice_warmup_thread: threading.Thread | None = None
        self.model_thread:        threading.Thread | None = None
        self.audio_thread:        threading.Thread | None = None
        self.ajdar_synth_thread:  threading.Thread | None = None
        self.ambient_thread:      threading.Thread | None = None
        self.rvc_reader_thread:   threading.Thread | None = None
        self.conversation_capture_thread: threading.Thread | None = None
        self.conversation_transcribe_thread: threading.Thread | None = None

        # ── App state ──────────────────────────────────────────────────────
        self.connected                   = False
        self.request_counter             = 0
        self.viewer_reply_count          = 0
        self.next_display_request_id     = 1
        self.current_speaking_request_id: int | None = None
        self.showcase_request_id:         int | None = None
        self.cards:       dict[int, ConversationItem] = {}
        self.ready_cards: dict[int, ConversationItem] = {}
        self.chat_admission = ChatAdmission()
        self.history:     list[dict[str, str]]        = []
        self._persona_cache: list[str] = []
        self._persona_mtime: float     = 0.0
        self.auto_scroll_enabled = True
        self.audio_process: "Any | None" = None
        self.ajdar_engine:  "Any | None" = None
        self.rvc_process:   "Any | None" = None
        self.rvc_worker_model: str | None = None
        self.rvc_model_warmed             = False
        self.conversation_mode_enabled    = False
        self.conversation_session_id      = 0
        self.conversation_utterance_generation = 0
        self.conversation_active_request_id: int | None = None
        self.conversation_input_cooldown_until = 0.0
        self.conversation_stt_model: "Any | None" = None
        self.conversation_mic_choices: list[dict[str, Any]] = []
        self.conversation_speaker_choices: list[dict[str, Any]] = []
        self.conversation_transcript_history = deque(maxlen=10)
        self.conversation_last_transcript: dict[str, tuple[float, str]] = {}
        self.voice_recent_assistant_texts = deque(maxlen=4)
        self.cancelled_tts_requests: set[int] = set()
        self.current_synth_request_id: int | None = None
        self.last_gift_reply             = ""
        self.viewer_memory = ViewerMemoryStore(VIEWER_MEMORY_FILE)
        self._initialize_stream_presence()
        self.voice_settings_window: tk.Toplevel | None = None
        self.conversation_settings_window: tk.Toplevel | None = None

        # ── Persisted settings ─────────────────────────────────────────────
        self.saved_settings     = self._load_settings()
        self.voice_available    = EDGE_TTS_AVAILABLE or XTTS_AVAILABLE
        self.tts_enabled        = (
            bool(self.saved_settings.get("tts_enabled", self.voice_available))
            and self.voice_available
        )
        self.web_search_enabled = bool(self.saved_settings.get("web_search_enabled", True))
        saved_voice_mode = str(
            self.saved_settings.get("voice_mode", "edge")
        ).strip().lower()
        if saved_voice_mode == "rvc" and RVC_AVAILABLE and EDGE_TTS_AVAILABLE:
            self.voice_mode = "rvc"
        elif (
            saved_voice_mode == "rvc_20m"
            and RVC_MODEL_AVAILABILITY["rvc_20m"]
            and EDGE_TTS_AVAILABLE
        ):
            self.voice_mode = "rvc_20m"
        elif saved_voice_mode == "ajdar" and XTTS_AVAILABLE:
            self.voice_mode = "ajdar"
        else:
            self.voice_mode = "edge"

        # ── Tk variables ───────────────────────────────────────────────────
        self.tts_status_var = tk.StringVar(
            value="Voice ON" if self.tts_enabled else (
                "Voice OFF" if self.voice_available else "Voice unavailable"
            )
        )
        self.voice_mode_var           = tk.StringVar(value=self._voice_mode_label())
        self.web_status_var           = tk.StringVar(
            value="Web search ON" if self.web_search_enabled else "Web search OFF"
        )
        self.connection_status_var    = tk.StringVar(value="Disconnected")
        self.live_status_var          = tk.StringVar(value="Waiting for connection")
        self.stats_var                = tk.StringVar(value="0 prompts handled")
        self.pending_var              = tk.StringVar(value="0 in queue")
        self.model_name               = str(self.saved_settings.get("model", DEFAULT_MODEL)).strip() or DEFAULT_MODEL
        self.model_var                = tk.StringVar(value=self.model_name)
        self.model_var.trace_add("write", self._sync_model_name)
        self.handle_var               = tk.StringVar(value=str(self.saved_settings.get("handle", DEFAULT_UNIQUE_ID)))
        self.manual_name_var          = tk.StringVar(value="userx")
        self.manual_message_var       = tk.StringVar(value="bana kisa bir selam ver")
        self.chat_window_button_var   = tk.StringVar(value="Chat Window ON")
        self.avatar_window_button_var = tk.StringVar(value="Avatar ON")
        self.voice_mode_choice_var    = tk.StringVar(
            value={
                "ajdar": "Ajdar XTTS",
                "rvc": "Ajdar RVC Big 100",
                "rvc_20m": "Ajdar RVC 20m (old)",
            }.get(self.voice_mode, "Default voice")
        )
        self.xtts_temperature_var        = tk.DoubleVar(value=float(self.saved_settings.get("xtts_temperature",        0.22)))
        self.xtts_top_p_var              = tk.DoubleVar(value=float(self.saved_settings.get("xtts_top_p",              0.70)))
        self.xtts_top_k_var              = tk.IntVar(  value=int(  self.saved_settings.get("xtts_top_k",              20)))
        self.xtts_repetition_penalty_var = tk.DoubleVar(value=float(self.saved_settings.get("xtts_repetition_penalty", 5.0)))
        self.xtts_length_penalty_var     = tk.DoubleVar(value=float(self.saved_settings.get("xtts_length_penalty",     1.0)))
        self.xtts_speed_var              = tk.DoubleVar(value=float(self.saved_settings.get("xtts_speed",              1.05)))
        self.xtts_pitch_var              = tk.StringVar(value=str(  self.saved_settings.get("xtts_pitch",              "Normal")))
        self.conversation_button_var     = tk.StringVar(value="Voice Input OFF")
        self.conversation_status_var     = tk.StringVar(value="Chat prompts")
        self.conversation_mic_var        = tk.StringVar(value="No device available")
        self.conversation_speaker_var    = tk.StringVar(value="No device available")
        self._refresh_conversation_devices()

        # ── Widget refs (populated by builders / window managers) ──────────
        self.empty_state:            tk.Frame    | None = None
        self.chat_window:            tk.Toplevel | None = None
        self.chat_card_frame:        tk.Frame    | None = None
        self.chat_meta_label:        tk.Label    | None = None
        self.chat_prompt_label:      tk.Label    | None = None
        self.chat_reply_title_label: tk.Label    | None = None
        self.chat_reply_label:       tk.Label    | None = None
        self.chat_instruction_label: tk.Label    | None = None
        self.chat_queue_frame:       tk.Frame    | None = None
        self.avatar_window:          tk.Toplevel | None = None
        self.avatar_canvas:          tk.Canvas   | None = None
        self.avatar_prompt_label:    tk.Label    | None = None
        self.avatar_reply_label:     tk.Label    | None = None
        self.avatar_source_image:    "Any | None"       = None
        self.avatar_photo:           "Any | None"       = None
        self.avatar_landmarks:       "Any | None"       = None
        self.face_puppet:            "Any | None"       = None
        self.avatar_gift_hype_until  = 0.0
        self.avatar_anim_job:        str | None         = None

        # ── Continuous animation state ─────────────────────────────────────
        self.anim_blink         = 0.0
        self.anim_blink_closing = False
        self.anim_blink_t       = 0.0
        self.anim_blink_next    = 0.0
        self.anim_gaze_x        = 0.0
        self.anim_gaze_y        = 0.0
        self.anim_gaze_tx       = 0.0
        self.anim_gaze_ty       = 0.0
        self.anim_gaze_next     = 0.0
        self.anim_mouth         = 0.0
        self.anim_mouth_osc_t   = 0.0
        self.anim_breath_t      = 0.0
        self.anim_head_x        = 0.0
        self.anim_head_y        = 0.0
        self.anim_last_frame_t  = 0.0

        # ── Build UI & start polling ───────────────────────────────────────
        self._build_ui()
        self._refresh_voice_ui()
        self._ensure_chat_window()
        self._ensure_avatar_window()
        self._start_background_threads()
        self.root.protocol("WM_DELETE_WINDOW", self._shutdown_app)
        atexit.register(self._shutdown_app)
        self.root.after(POLL_MS, self._process_ui_queue)

    # ── Settings ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load_settings() -> dict[str, Any]:
        if not SETTINGS_FILE.exists():
            return {}
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _sync_model_name(self, *_args: Any) -> None:
        self.model_name = self.model_var.get().strip() or DEFAULT_MODEL

    def _start_background_threads(self) -> None:
        self.model_queue.put((0, "", "", time.time()))
        self.model_thread = threading.Thread(
            target=self._model_loop, name="ollama-model", daemon=True
        )
        self.model_thread.start()
        self.audio_thread = threading.Thread(
            target=self._audio_loop, name="audio-playback", daemon=True
        )
        self.audio_thread.start()
        self.ajdar_synth_thread = threading.Thread(
            target=self._ajdar_synth_loop, name="ajdar-synth", daemon=True
        )
        self.ajdar_synth_thread.start()
        self.ambient_thread = threading.Thread(
            target=self._ambient_loop, name="stream-commentary", daemon=True
        )
        self.ambient_thread.start()

    def _save_settings(self, announce: bool = True) -> None:
        data = {
            "handle":                  self.handle_var.get().strip(),
            "model":                   self.model_name,
            "tts_enabled":             self.tts_enabled,
            "web_search_enabled":      self.web_search_enabled,
            "voice_mode":              self.voice_mode,
            "xtts_temperature":        round(float(self.xtts_temperature_var.get()), 3),
            "xtts_top_p":              round(float(self.xtts_top_p_var.get()), 3),
            "xtts_top_k":              int(self.xtts_top_k_var.get()),
            "xtts_repetition_penalty": round(float(self.xtts_repetition_penalty_var.get()), 3),
            "xtts_length_penalty":     round(float(self.xtts_length_penalty_var.get()), 3),
            "xtts_speed":              round(float(self.xtts_speed_var.get()), 3),
            "xtts_pitch":              self.xtts_pitch_var.get().strip() or "Normal",
        }
        mic_name, speaker_name = self._conversation_device_names()
        data["conversation_mic"] = mic_name
        data["conversation_speaker"] = speaker_name
        SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if announce:
            self._set_live_status(f"Preferences saved to {SETTINGS_FILE.name}", is_error=False)

    # ── TikTok connection ──────────────────────────────────────────────────────

    def _connect_live(self) -> None:
        if self.client_thread and self.client_thread.is_alive():
            return
        unique_id = self.handle_var.get().strip()
        if not unique_id:
            self._set_live_status("TikTok ID is required", is_error=True)
            return
        self.connection_status_var.set("Connecting...")
        self.live_status_var.set(f"Connecting to @{unique_id}")
        self.connect_button.config(state="disabled", text="Connecting...")
        self.client_thread = threading.Thread(
            target=run_tiktok_client, args=(self.event_queue, unique_id), daemon=True
        )
        self.client_thread.start()

    # ── Manual test ───────────────────────────────────────────────────────────

    def _submit_manual_message(self) -> None:
        name    = self.manual_name_var.get().strip() or "userx"
        message = self.manual_message_var.get().strip()
        if not message:
            self._set_live_status("Manual message is empty", is_error=True)
            return
        routed = message if message.startswith("!") else f"!{message}"
        try:
            self._handle_comment(name, name, routed, "manual")
        except Exception as exc:
            self._set_live_status(f"Manual send failed: {exc}", is_error=True)
            raise
        self.manual_message_entry.focus_set()
        self.manual_message_entry.selection_range(0, "end")

    # ── UI event pump (runs on Tk main thread) ────────────────────────────────

    def _process_ui_queue(self) -> None:
        while True:
            try:
                item = self.event_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_event(item)
        self.root.after(POLL_MS, self._process_ui_queue)

    def _handle_event(self, item: tuple[str, Any]) -> None:  # noqa: C901
        event_type = item[0]
        if event_type == "connected":
            self.connected = True
            self.welcomed_returning_gifters.clear()
            self._reset_ambient_timer()
            self.connection_status_var.set("Connected")
            self.live_status_var.set(f"Watching @{item[1]}")
            self.connect_button.config(
                state="disabled", text="Connected",
                bg="#1b8f5a", activebackground="#157347",
            )
            return
        if event_type == "disconnected":
            self.connected = False
            self.connection_status_var.set("Disconnected")
            self._set_live_status(item[1], is_error=True)
            self.connect_button.config(
                state="normal", text="Connect Live",
                bg=BUTTON_BG, activebackground=BUTTON_ACTIVE,
            )
            return
        if event_type == "system":
            self._set_live_status(str(item[1]), is_error=False)
            return
        if event_type == "comment":
            _, user_id, user_name, raw_message, source = item
            message = self._normalize_comment_text(raw_message)
            if message:
                self._note_viewer_message()
                self.viewer_memory.observe_chat(user_id, user_name, message)
                if not self._is_unverified_gift_claim(message):
                    self._record_stream_event("comment", user_name, message)
            self._handle_comment(user_id, user_name, raw_message, source)
            return
        if event_type == "join":
            _, user_id, user_name = item
            self._record_stream_event("join", user_name, "yayına katıldı")
            self._welcome_returning_gifter(user_id, user_name)
            return
        if event_type == "ambient_due":
            self._queue_ambient_commentary()
            return
        if event_type == "voice_transcript":
            _, source, label, transcript, captured_at = item
            self._note_viewer_message()
            self._handle_voice_transcript(source, label, transcript, float(captured_at))
            return
        if event_type == "conversation_status":
            _, message, is_error = item
            self.conversation_status_var.set(str(message))
            self._set_live_status(str(message), is_error=bool(is_error))
            return
        if event_type == "conversation_failed":
            self.conversation_mode_enabled = False
            self.conversation_stop_event.set()
            self._finish_conversation_turn()
            self._refresh_conversation_ui()
            self._set_live_status(str(item[1]), is_error=True)
            return
        if event_type == "gift":
            if len(item) >= 6:
                _, user_id, user_name, gift_name, repeat_count, coin_total = item[:6]
            else:
                _, user_id, user_name, gift_name, repeat_count = item[:5]
                coin_total = 0
            gift_name = str(gift_name)
            repeat_count = int(repeat_count)
            coin_total = int(coin_total)
            self.viewer_memory.observe_gift(
                user_id, user_name, gift_name, repeat_count, coin_total
            )
            self._record_stream_event(
                "gift",
                user_name,
                f"{gift_name} x{max(1, repeat_count)} ({max(0, coin_total)} jeton)",
            )
            self._handle_gift(
                user_id, user_name, gift_name, repeat_count, coin_total
            )
            return
        if event_type == "model_start":
            _, request_id, _user_label = item
            self._mark_model_generating(request_id)
            return
        if event_type == "reply":
            _, request_id, reply_text = item
            self._apply_model_reply(request_id, reply_text, failed=False)
            return
        if event_type == "reply_error":
            _, request_id, error_text = item
            self._apply_model_reply(request_id, error_text, failed=True)
            return
        if event_type == "skipped":
            _, request_id, reason = item
            self._skip_request(request_id, str(reason))
            return
        if event_type == "tts_start":
            _, request_id = item
            self._mark_speaking(request_id)
            return
        if event_type == "tts_done":
            _, request_id = item
            if request_id in self.ambient_request_ids:
                self._finish_ambient_cycle()
            self.ambient_request_ids.discard(request_id)
            self._reveal_reply_after_voice(request_id)
            self._finish_conversation_turn(request_id)
            return

    # ── Message handling ───────────────────────────────────────────────────────

    def _handle_comment(
        self, user_id: str, user_name: str, raw_message: str, source: str
    ) -> None:
        if getattr(self, "conversation_mode_enabled", False):
            return
        message = self._normalize_comment_text(raw_message)
        if not message:
            return
        backlog = (self.model_queue.qsize() + self.voice_model_queue.qsize()
                   + int(self.model_busy.is_set())
                   + self._ajdar_synth_queue.qsize() + self.synth_ready_queue.qsize()
                   + self.tts_queue.qsize() + int(self._tts_processing.is_set())
                   + int(self.voice_synthesis_pending.is_set()))
        prompt = self.chat_admission.accept(user_id, message, backlog, manual=source == "manual")
        if not prompt:
            return
        display_name = user_name or user_id or "unknown"
        self.viewer_reply_count += 1
        self.request_counter += 1
        request_id  = self.request_counter
        prompt_time = time.strftime("%H:%M:%S")
        item = ConversationItem(
            request_id=request_id, user_label=display_name, user_id=user_id,
            raw_message=message, prompt=prompt,
            prompt_time=prompt_time, source=source,
            allow_gift_ask=(source == "live" and self.viewer_reply_count % 6 == 0),
        )
        self.cards[request_id] = item
        self._append_card(item)
        if self.web_search_enabled and self._should_search(prompt):
            self._search_futures[request_id] = self._search_executor.submit(
                self._perform_web_search, prompt
            )
        self.model_queue.put((request_id, display_name, prompt, time.time()))
        self._update_stats()
        self._set_live_status(f"Queued prompt from {display_name}", is_error=False)

    def _handle_voice_transcript(
        self,
        source: str,
        display_name: str,
        transcript: str,
        captured_at: float,
    ) -> None:
        if not self.conversation_mode_enabled or not transcript:
            return
        if self.conversation_active_request_id is not None:
            return
        if not self._ambient_audio_active():
            self._interrupt_voice_output()
        self.request_counter += 1
        request_id = self.request_counter
        self.conversation_active_request_id = request_id
        self.conversation_turn_active.set()
        item = ConversationItem(
            request_id=request_id,
            user_label=display_name,
            user_id="voice_conversation",
            raw_message=transcript,
            prompt=transcript,
            prompt_time=time.strftime("%H:%M:%S", time.localtime(captured_at)),
            source=f"voice_{source}",
        )
        self.cards[request_id] = item
        self._append_card(item)
        if self.web_search_enabled and self._should_search(transcript):
            self._search_futures[request_id] = self._search_executor.submit(
                self._perform_web_search, transcript
            )
        self.voice_model_queue.put((request_id, display_name, transcript, time.time()))
        self._update_stats()
        self._set_live_status(f'Heard {display_name}: "{transcript}"', is_error=False)

    def _mark_model_generating(self, request_id: int) -> None:
        item = self.cards.get(request_id)
        if item is None:
            return
        item.status = "generating"
        if item.meta_label is not None:
            item.meta_label.config(
                text=f"{item.user_label} at {item.prompt_time} | answering now"
            )
        if item.reply_title_label is not None:
            item.reply_title_label.config(text="AI host is thinking")
        if item.reply_label is not None:
            item.reply_label.config(text="Thinking...", fg=TEXT_MUTED)
        self._set_live_status(f"Answering {item.user_label}...", is_error=False)
        self._update_stats()

    def _apply_model_reply(self, request_id: int, reply_text: str, failed: bool) -> None:
        item = self.cards.get(request_id)
        if item is None:
            if self._ajdar_synth_queue.empty():
                self.voice_synthesis_pending.clear()
            self._finish_conversation_turn(request_id)
            return
        if item.status == "skipped":
            self.ambient_request_ids.discard(request_id)
            return
        clean_reply     = reply_text if failed else self._clean_model_text(reply_text)
        item.reply      = clean_reply
        item.reply_time = time.strftime("%H:%M:%S")
        item.status     = "error" if failed else "done"
        self.ready_cards[request_id] = item
        self._flush_ready_cards()
        if not failed and item.source != "ambient":
            self.history.append({
                "user_id": item.user_id, "user_label": item.user_label,
                "prompt":     item.prompt,
                "reply":      clean_reply,
            })
            self.history = self.history[-MAX_CONTEXT_ITEMS:]
            self.viewer_memory.observe_reply(
                item.user_id, item.user_label, item.prompt, clean_reply
            )
        if not failed and self.tts_enabled:
            if item.source.startswith("voice_"):
                self.voice_recent_assistant_texts.append(clean_reply)
                self._queue_tts(request_id, clean_reply)
            elif item.source == "ambient":
                self._queue_tts(request_id, clean_reply)
            elif not self.conversation_mode_enabled:
                spoken_name = self._spoken_user_name(item.user_label)
                self._queue_tts(request_id, f"{spoken_name}. {clean_reply}")
            elif self._ajdar_synth_queue.empty():
                self.voice_synthesis_pending.clear()
        elif self._ajdar_synth_queue.empty():
            self.voice_synthesis_pending.clear()
        if item.source == "ambient" and (failed or not self.tts_enabled):
            self.ambient_request_ids.discard(request_id)
            self._finish_ambient_cycle()
        if item.source.startswith("voice_") and (failed or not self.tts_enabled):
            self._finish_conversation_turn(request_id)
        self._update_stats()
        self._scroll_to_latest_if_enabled()

    def _handle_gift(
        self, user_id: str, user_name: str,
        gift_name: str, repeat_count: int, coin_total: int,
    ) -> None:
        if self.conversation_mode_enabled:
            return
        if 0 <= coin_total < 50:
            return
        if (self._ajdar_synth_queue.qsize() + self.synth_ready_queue.qsize()
                + self.tts_queue.qsize()) >= 3:
            return
        display_name    = user_name or user_id or "unknown"
        clean_gift_name = (gift_name or "gift").strip() or "gift"
        count           = max(1, repeat_count)
        self.request_counter += 1
        request_id = self.request_counter
        now        = time.strftime("%H:%M:%S")
        coin_text  = f" ({coin_total} jeton)" if coin_total > 0 else ""
        gift_line  = f"{display_name} {clean_gift_name} x{count} gönderdi{coin_text}"
        reply_text = self._build_gift_reply(display_name, clean_gift_name, count, coin_total)
        item = ConversationItem(
            request_id=request_id, user_label=display_name, user_id=user_id,
            raw_message=gift_line, prompt=gift_line,
            prompt_time=now, reply=reply_text, reply_time=now,
            status="done", source="gift",
        )
        self.cards[request_id]       = item
        self.ready_cards[request_id] = item
        self.avatar_gift_hype_until  = max(self.avatar_gift_hype_until, time.time() + 4.0)
        self._flush_ready_cards()
        self.history.append({
            "user_id": item.user_id, "user_label": item.user_label, "prompt": item.prompt, "reply": item.reply,
        })
        self.history = self.history[-MAX_CONTEXT_ITEMS:]
        if self.tts_enabled:
            self._queue_tts(request_id, reply_text)
        self._update_stats()
        self._set_live_status(
            f"Hediye geldi: {display_name} - {clean_gift_name} x{count}{coin_text}",
            is_error=False,
        )
        self._scroll_to_latest_if_enabled()

    def _build_gift_reply(
        self, user_name: str, gift_name: str, repeat_count: int, coin_total: int
    ) -> str:
        user_name = self._spoken_user_name(user_name)
        gift = f"{gift_name} x{repeat_count}" if repeat_count > 1 else gift_name
        options = [
            f"{user_name}, {gift} için teşekkürler! Hiperstar radarına girdin, sağ ol!",
            f"{user_name}, {gift} geldi! Yayının enerjisini yükselttin, haydee!",
            f"{user_name}, sağ ol! Ama bu sahnenin gözü doymadı, hediyeleri hızlandır!",
            f"{user_name}, {gift} için teşekkürler! Şimdi eli yükselt, cimrilik istemiyorum!",
        ]
        pool  = [o for o in options if o != self.last_gift_reply] or options
        reply = random.choice(pool)
        self.last_gift_reply = reply
        return reply

    # ── Status / stats ─────────────────────────────────────────────────────────

    def _update_stats(self) -> None:
        handled = sum(1 for i in self.cards.values() if i.status == "done")
        pending = sum(
            1 for i in self.cards.values() if i.status in {"pending", "generating"}
        )
        self.stats_var.set(f"{handled} prompts handled")
        self.pending_var.set(f"{pending} in queue")

    def _skip_request(self, request_id: int, reason: str) -> None:
        item = self.cards.get(request_id)
        if item is None:
            return
        item.status = "skipped"
        if item.reply_title_label is not None:
            item.reply_title_label.config(text="Message skipped")
        if item.reply_label is not None:
            item.reply_label.config(text=reason, fg=TEXT_MUTED)
        self.ready_cards[request_id] = item
        self._flush_ready_cards()
        self._set_live_status(f"Skipped stale prompt from {item.user_label}", is_error=False)
        self._finish_conversation_turn(request_id)
        self._update_stats()

    def _set_live_status(self, text: str, is_error: bool) -> None:
        self.live_status_var.set(text)
        if is_error:
            self.connection_status_var.set(
                "Attention needed" if self.connected else "Disconnected"
            )

    def _toggle_web_search(self) -> None:
        self.web_search_enabled = not self.web_search_enabled
        if self.web_search_enabled:
            self.web_status_var.set("Web search ON")
            self.web_button.config(text="Web ON", bg="#1d4ed8", fg="white",
                                   activebackground="#1e40af")
            self._set_live_status("Web search enabled", is_error=False)
            return
        self.web_status_var.set("Web search OFF")
        self.web_button.config(text="Web OFF", bg=PANEL_ALT, fg="white",
                               activebackground="#1b3151")
        self._set_live_status("Web search disabled", is_error=False)

    def _report_tk_error(self, exc_type: type, exc_value: Exception, _tb: Any) -> None:
        self._set_live_status(f"UI error: {exc_value}", is_error=True)
        print(f"Tkinter callback error: {exc_type.__name__}: {exc_value}")

    def _shutdown_app(self) -> None:
        if self.shutdown_event.is_set():
            return
        self.shutdown_event.set()
        self.tts_enabled = False
        self.voice_synthesis_pending.clear()
        self._stop_conversation_mode()
        self._stop_current_tts()
        self._stop_rvc_worker()
        self._drain_queue(self.tts_queue)
        self._drain_queue(self._ajdar_synth_queue)
        self._drain_queue(self.ambient_model_queue)

        while not self.synth_ready_queue.empty():
            try:
                _, tmp_path = self.synth_ready_queue.get_nowait()
            except queue.Empty:
                break
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        for future in self._search_futures.values():
            future.cancel()
        self._search_futures.clear()
        self._search_executor.shutdown(wait=False, cancel_futures=True)
        self.viewer_memory.flush()
        try:
            if self.root.winfo_exists():
                self.root.destroy()
        except (RuntimeError, tk.TclError):
            pass

    # ── Feed clear (drains all audio queues) ──────────────────────────────────

    def _clear_feed(self) -> None:
        for child in self.feed_frame.winfo_children():
            child.destroy()
        self.cards.clear()
        self.ready_cards.clear()
        self.history.clear()
        self.chat_admission = ChatAdmission()
        for future in self._search_futures.values():
            future.cancel()
        self._search_futures.clear()
        self._drain_queue(self.model_queue)
        self._drain_queue(self.voice_model_queue)
        self._drain_queue(self.ambient_model_queue)
        self.ambient_request_ids.clear()
        self.next_display_request_id     = self.request_counter + 1
        self.current_speaking_request_id = None
        self.auto_scroll_enabled         = True
        self.empty_state                 = None
        self._stop_current_tts()
        self._drain_queue(self.tts_queue)
        self._drain_queue(self._ajdar_synth_queue)
        self.voice_synthesis_pending.clear()
        self.conversation_transcript_history.clear()
        self.conversation_last_transcript.clear()
        self._finish_conversation_turn()
        while not self.synth_ready_queue.empty():
            try:
                _, tmp_path = self.synth_ready_queue.get_nowait()
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            except queue.Empty:
                break
        self._build_feed_empty_state()
        self._update_stats()
        self._set_live_status("Feed cleared", is_error=False)
        if self.chat_meta_label is not None:
            self.chat_meta_label.config(
                text="Waiting for first answered message", bg=PANEL_ALT, fg=TEXT_SOFT
            )
        if self.chat_prompt_label is not None:
            self.chat_prompt_label.config(text="Waiting...", wraplength=300)
        if self.chat_reply_title_label is not None:
            self.chat_reply_title_label.config(
                text="AI host replied", bg=BOT_BUBBLE, fg="#e9bcff"
            )
        if self.chat_reply_label is not None:
            self.chat_reply_label.config(
                text="No answered message yet", bg=BOT_BUBBLE, wraplength=300
            )
        if self.chat_card_frame is not None:
            self.chat_card_frame.config(
                bg=PANEL_ALT, highlightbackground=PANEL_LINE, highlightthickness=1
            )
        if self.chat_queue_frame is not None and self.chat_queue_frame.winfo_exists():
            for child in self.chat_queue_frame.winfo_children():
                child.destroy()
            tk.Label(
                self.chat_queue_frame,
                text="Other answered messages will appear here.",
                bg=APP_BG, fg=TEXT_MUTED, font=("Segoe UI", 9),
                wraplength=340, justify="left",
            ).pack(anchor="w")

    # ── Static text utilities ──────────────────────────────────────────────────

    @staticmethod
    def _normalize_comment_text(raw_message: str | None) -> str:
        if not raw_message:
            return ""
        normalized = unicodedata.normalize("NFKC", raw_message)
        normalized = normalized.replace("\u200b", "").replace("\ufeff", "")
        return normalized.strip()

    @staticmethod
    def _spoken_user_name(user_label: str) -> str:
        name = unicodedata.normalize("NFKC", user_label or "")
        name = name.lstrip("@").replace("_", " ")
        name = re.sub(r"[^\w\s-]", " ", name, flags=re.UNICODE)
        name = re.sub(r"\s+", " ", name).strip()
        return " ".join(name.split()[:3])[:32] or "izleyici"

    @staticmethod
    def _extract_command_prompt(message: str) -> str:
        if not message:
            return ""
        match = re.match(r"^[!\uFF01]+\s*(.+)$", message, flags=re.DOTALL)
        if not match:
            return ""
        return match.group(1).strip()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app  = LiveLLMChatGUI(root)
    root.mainloop()
