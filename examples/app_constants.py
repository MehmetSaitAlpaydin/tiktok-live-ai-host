"""Application-wide constants, colour tokens, paths and optional-dependency flags.

Import this module everywhere instead of duplicating constants.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ── Optional dependencies ─────────────────────────────────────────────────────

try:
    import edge_tts  # noqa: F401
    EDGE_TTS_AVAILABLE = True
except Exception:
    EDGE_TTS_AVAILABLE = False

try:
    from PIL import Image, ImageDraw, ImageTk  # noqa: F401
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

try:
    import cv2  # noqa: F401
    import numpy as np  # noqa: F401
    from mediapipe.tasks.python import BaseOptions  # noqa: F401
    from mediapipe.tasks.python import vision as mp_vision  # noqa: F401
    import mediapipe as mp  # noqa: F401
    MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False

XTTS_AVAILABLE = False
AJDAR_PITCH_PRESETS: dict[str, float] = {"low": 0.92, "normal": 1.0, "high": 1.08}

try:
    _XTTS_DIR = Path(__file__).resolve().parent.parent / "SLM" / "tts_standalone"
    if str(_XTTS_DIR) not in sys.path:
        sys.path.insert(0, str(_XTTS_DIR))
    from ajdar_xtts import AjdarXTTS  # noqa: F401
    XTTS_AVAILABLE = True
except Exception:
    AjdarXTTS = None  # type: ignore[assignment]

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent
_SLM_DIR = ROOT_DIR / "SLM"
if str(_SLM_DIR) not in sys.path:
    sys.path.insert(0, str(_SLM_DIR))

FACE_PUPPET_AVAILABLE = False
_FacePuppet = None  # face mesh puppet disabled – pixel fallback always used

PROFILE_DIR = Path(os.environ.get("LIVE_HOST_PROFILE", ROOT_DIR / "profiles" / "mira"))
PROFILE_DEFAULTS = {
    "mira": ("Mira Vale", "tr-TR-EmelNeural"),
    "deniz": ("Deniz Arven", "tr-TR-AhmetNeural"),
}
_profile_name, _profile_voice = PROFILE_DEFAULTS.get(
    PROFILE_DIR.name, ("Live Host", "tr-TR-AhmetNeural")
)
HOST_NAME = os.environ.get("LIVE_HOST_NAME", _profile_name)
PERSONA_FILE = PROFILE_DIR / "persona.txt"
SETTINGS_FILE       = ROOT_DIR / "SLM" / "live_llm_chat_settings.json"
VIEWER_MEMORY_FILE  = ROOT_DIR / "SLM" / "viewer_memory.json"
FACE_LANDMARKER_MODEL = ROOT_DIR / "SLM" / "face_landmarker.task"

APPLIO_DIR          = Path(os.environ.get("AJDAR_APPLIO_DIR", r"G:\applio"))
APPLIO_PYTHON       = APPLIO_DIR / "env" / "python.exe"
RVC_WORKER_PATH     = ROOT_DIR / "examples" / "rvc_worker.py"
RVC_MODELS = {
    "rvc": (
        APPLIO_DIR / "logs" / "ajdar_big_45m" / "ajdar_big_45m_100e_9100s.pth",
        APPLIO_DIR / "logs" / "ajdar_big_45m" / "ajdar_big_45m.index",
    ),
    "rvc_20m": (
        APPLIO_DIR / "logs" / "ajdar_tr_20m" / "ajdar_tr_20m_100e_5900s.pth",
        APPLIO_DIR / "logs" / "ajdar_tr_20m" / "ajdar_tr_20m.index",
    ),
}
RVC_MODEL_AVAILABILITY = {
    key: all(path.exists() for path in (APPLIO_PYTHON, RVC_WORKER_PATH, *paths))
    for key, paths in RVC_MODELS.items()
}
RVC_AVAILABLE = RVC_MODEL_AVAILABILITY["rvc"]

AVATAR_IMAGE_CANDIDATES = [
    PROFILE_DIR / "portrait.png",
    PROFILE_DIR / "portrait.jpg",
    PROFILE_DIR / "portrait.jpeg",
]

# ── App / connection config ───────────────────────────────────────────────────

DEFAULT_UNIQUE_ID      = ""
DEFAULT_MODEL          = "gemma4:26b"
OLLAMA_CHAT_URL        = "http://127.0.0.1:11434/api/chat"
OLLAMA_REQUEST_TIMEOUT = 45
OLLAMA_WARMUP_TIMEOUT  = 180
OLLAMA_KEEP_ALIVE      = "30m"
MAX_QUEUE_AGE_SECONDS  = 35
MAX_CONTEXT_ITEMS      = 18
POLL_MS                = 50
TTS_VOICE              = os.environ.get("LIVE_HOST_VOICE", _profile_voice)
SEARCH_RESULT_LIMIT    = 3
SEARCH_CONTEXT_WAIT_SECONDS = 0.5

# ── Generated stream commentary ───────────────────────────────────────────────

AMBIENT_INTERVAL_SECONDS = 120.0
VIEWER_SILENCE_BEFORE_CHATTER = 15.0
AMBIENT_RESTART_DELAY = 2.5

# ── Window dimensions ─────────────────────────────────────────────────────────

WINDOW_WIDTH        = 1280
WINDOW_HEIGHT       = 860
CHAT_WINDOW_WIDTH   = 430
CHAT_WINDOW_HEIGHT  = 860
AVATAR_WINDOW_WIDTH  = 470
AVATAR_WINDOW_HEIGHT = 760

# ── MediaPipe landmark indices ────────────────────────────────────────────────

MOUTH_LANDMARKS      = [61, 291, 0, 17, 78, 308, 13, 14]
LEFT_EYE_LANDMARKS   = [33, 133, 159, 145, 160, 144]
RIGHT_EYE_LANDMARKS  = [362, 263, 386, 374, 387, 373]

# ── Colour palette ────────────────────────────────────────────────────────────

APP_BG        = "#07111f"
PANEL_BG      = "#0e1a2b"
PANEL_ALT     = "#13233a"
PANEL_LINE    = "#1f3a5a"
TEXT_MAIN     = "#e8f1ff"
TEXT_MUTED    = "#8ea8c9"
TEXT_SOFT     = "#b7c8e4"
ACCENT        = "#ff7a59"
ACCENT_ALT    = "#ffd166"
SUCCESS       = "#4ade80"
ERROR         = "#fb7185"
INPUT_BG      = "#081221"
BUTTON_BG     = "#ff7a59"
BUTTON_ACTIVE = "#ef6541"
USER_BUBBLE   = "#14304f"
BOT_BUBBLE    = "#281d3d"
