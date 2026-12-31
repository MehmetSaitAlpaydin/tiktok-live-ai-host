"""Microphone and Windows loopback input for spoken conversation mode."""

from __future__ import annotations

import math
import os
import queue
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

import numpy as np
from scipy.signal import resample_poly

try:
    import pyaudiowpatch as pyaudio
except Exception:
    pyaudio = None

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None


STT_SAMPLE_RATE = 16_000
STT_MODEL_NAME = "small"
MAX_UTTERANCE_SECONDS = 16.0
END_SILENCE_SECONDS = 0.75
PRE_ROLL_SECONDS = 1.5


@dataclass
class _AudioSegmenter:
    source: str
    noise_floor: float = 100.0
    active: bool = False
    start_hits: int = 0
    silence_seconds: float = 0.0
    voiced_seconds: float = 0.0
    total_seconds: float = 0.0
    pre_roll: deque[tuple[np.ndarray, float]] = field(default_factory=deque)
    chunks: list[np.ndarray] = field(default_factory=list)

    def reset(self) -> None:
        self.active = False
        self.start_hits = 0
        self.silence_seconds = 0.0
        self.voiced_seconds = 0.0
        self.total_seconds = 0.0
        self.chunks.clear()
        self.pre_roll.clear()

    def feed(self, samples: np.ndarray, sample_rate: int) -> tuple[bool, np.ndarray | None]:
        if samples.size == 0:
            return False, None
        duration = samples.size / float(sample_rate)
        rms = math.sqrt(float(np.mean(samples.astype(np.float32) ** 2)))
        minimum = 180.0 if self.source == "mic" else 90.0
        threshold = max(minimum, self.noise_floor * 2.8)
        speech = rms >= threshold
        started = False

        if not self.active:
            self.pre_roll.append((samples.copy(), duration))
            while sum(item[1] for item in self.pre_roll) > PRE_ROLL_SECONDS:
                self.pre_roll.popleft()
            if not speech:
                self.noise_floor = min(1200.0, self.noise_floor * 0.97 + rms * 0.03)
                self.start_hits = 0
                return False, None
            self.start_hits += 1
            if self.start_hits < 2:
                return False, None
            self.active = True
            started = True
            self.chunks = [item[0] for item in self.pre_roll]
            self.total_seconds = sum(item[1] for item in self.pre_roll)
            self.voiced_seconds = duration
            self.silence_seconds = 0.0
            self.pre_roll.clear()
            return started, None

        self.chunks.append(samples.copy())
        self.total_seconds += duration
        if speech:
            self.voiced_seconds += duration
            self.silence_seconds = 0.0
        else:
            self.silence_seconds += duration

        should_finish = (
            self.silence_seconds >= END_SILENCE_SECONDS
            or self.total_seconds >= MAX_UTTERANCE_SECONDS
        )
        if not should_finish:
            return started, None

        audio = np.concatenate(self.chunks) if self.chunks else np.empty(0, dtype=np.int16)
        valid = self.voiced_seconds >= 0.30 and audio.size > 0
        self.reset()
        return started, audio if valid else None


class ConversationAudioMixin:
    """Capture mic and speaker audio, segment speech, and transcribe it locally."""

    def _refresh_conversation_devices(self) -> None:
        try:
            microphones, speakers = self._enumerate_conversation_devices()
        except Exception:
            microphones, speakers = [], []
        self.conversation_mic_choices = microphones
        self.conversation_speaker_choices = speakers
        saved_mic = str(self.saved_settings.get("conversation_mic", ""))
        saved_speaker = str(self.saved_settings.get("conversation_speaker", ""))
        self.conversation_mic_var.set(
            self._preferred_device_display(microphones, saved_mic)
        )
        self.conversation_speaker_var.set(
            self._preferred_device_display(speakers, saved_speaker)
        )

    def _enumerate_conversation_devices(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if pyaudio is None:
            return [], []
        audio = pyaudio.PyAudio()
        try:
            wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
            host_index = int(wasapi["index"])
            microphones = []
            for index in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(index)
                if (
                    int(info.get("hostApi", -1)) == host_index
                    and int(info.get("maxInputChannels", 0)) > 0
                    and not info.get("isLoopbackDevice")
                ):
                    microphones.append(dict(info))
            speakers = [dict(info) for info in audio.get_loopback_device_info_generator()]
            try:
                default_loopback = audio.get_default_wasapi_loopback()
                self._mark_default_device(speakers, int(default_loopback["index"]))
            except Exception:
                pass
            try:
                default_input_name = str(
                    audio.get_default_input_device_info().get("name", "")
                )
            except Exception:
                default_input_name = ""
            for info in microphones:
                info["isDefault"] = self._device_names_match(
                    str(info.get("name", "")), default_input_name
                )
            return microphones, speakers
        finally:
            audio.terminate()

    @staticmethod
    def _mark_default_device(devices: list[dict[str, Any]], index: int) -> None:
        for info in devices:
            info["isDefault"] = int(info.get("index", -1)) == index

    @staticmethod
    def _device_names_match(left: str, right: str) -> bool:
        clean_left = re.sub(r"\s+", " ", left).strip().casefold()
        clean_right = re.sub(r"\s+", " ", right).strip().casefold()
        return clean_left == clean_right or clean_left[:24] == clean_right[:24]

    @staticmethod
    def _device_display(info: dict[str, Any]) -> str:
        marker = " (default)" if info.get("isDefault") else ""
        return f"{int(info['index'])}: {str(info['name']).strip()}{marker}"

    def _preferred_device_display(
        self, devices: list[dict[str, Any]], saved_name: str
    ) -> str:
        if not devices:
            return "No device available"
        for info in devices:
            if saved_name and self._device_names_match(str(info.get("name", "")), saved_name):
                return self._device_display(info)
        for info in devices:
            if info.get("isDefault"):
                return self._device_display(info)
        return self._device_display(devices[0])

    def _conversation_device_names(self) -> tuple[str, str]:
        mic = self._selected_device(self.conversation_mic_var.get(), self.conversation_mic_choices)
        speaker = self._selected_device(
            self.conversation_speaker_var.get(), self.conversation_speaker_choices
        )
        return (
            str(mic.get("name", "")) if mic else "",
            str(speaker.get("name", "")) if speaker else "",
        )

    @staticmethod
    def _selected_device(
        display: str, devices: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        match = re.match(r"^(\d+):", display)
        if not match:
            return None
        index = int(match.group(1))
        return next((info for info in devices if int(info["index"]) == index), None)

    def _toggle_conversation_mode(self) -> None:
        if self.conversation_mode_enabled:
            self._stop_conversation_mode()
        else:
            self._start_conversation_mode()

    def _start_conversation_mode(self) -> None:
        if pyaudio is None or WhisperModel is None:
            self._set_live_status("Voice input dependencies are unavailable", is_error=True)
            return
        mic = self._selected_device(
            self.conversation_mic_var.get(), self.conversation_mic_choices
        )
        speaker = self._selected_device(
            self.conversation_speaker_var.get(), self.conversation_speaker_choices
        )
        if mic is None or speaker is None:
            self._refresh_conversation_devices()
            mic = self._selected_device(
                self.conversation_mic_var.get(), self.conversation_mic_choices
            )
            speaker = self._selected_device(
                self.conversation_speaker_var.get(), self.conversation_speaker_choices
            )
        if mic is None or speaker is None:
            self._set_live_status("Choose a microphone and speaker first", is_error=True)
            return

        self._cancel_chat_backlog_for_conversation()
        self._interrupt_voice_output()
        self.conversation_turn_active.clear()
        self.conversation_active_request_id = None
        self.conversation_utterance_generation += 1
        self.conversation_input_cooldown_until = time.monotonic() + 0.5
        self._drain_queue(self.conversation_capture_queue)
        self._drain_queue(self.conversation_utterance_queue)
        self.conversation_stop_event.clear()
        self.conversation_mode_enabled = True
        self.conversation_session_id += 1
        session_id = self.conversation_session_id
        self._refresh_conversation_ui()
        self.conversation_capture_thread = threading.Thread(
            target=self._conversation_capture_loop,
            args=(dict(mic), dict(speaker), session_id),
            name="conversation-capture",
            daemon=True,
        )
        self.conversation_transcribe_thread = threading.Thread(
            target=self._conversation_transcribe_loop,
            args=(session_id,),
            name="conversation-stt",
            daemon=True,
        )
        self.conversation_transcribe_thread.start()
        self.conversation_capture_thread.start()
        self._set_live_status("Voice conversation mode is starting", is_error=False)

    def _stop_conversation_mode(self) -> None:
        was_enabled = self.conversation_mode_enabled
        self.conversation_mode_enabled = False
        self.conversation_session_id += 1
        self.conversation_utterance_generation += 1
        self.conversation_turn_active.clear()
        self.conversation_active_request_id = None
        self.conversation_stop_event.set()
        self._drain_queue(self.conversation_capture_queue)
        self._drain_queue(self.conversation_utterance_queue)
        self._refresh_conversation_ui()
        if was_enabled:
            self._set_live_status("Chat prompts resumed", is_error=False)

    def _refresh_conversation_ui(self) -> None:
        if self.conversation_mode_enabled:
            self.conversation_status_var.set("Listening to mic + speaker")
            self.conversation_button_var.set("Voice Input ON")
            if hasattr(self, "conversation_button"):
                self.conversation_button.config(
                    bg="#b45309", activebackground="#92400e", fg="white"
                )
        else:
            self.conversation_status_var.set("Chat prompts")
            self.conversation_button_var.set("Voice Input OFF")
            if hasattr(self, "conversation_button"):
                self.conversation_button.config(
                    bg="#234061", activebackground="#2c537e", fg="white"
                )

    def _conversation_capture_loop(
        self,
        mic_info: dict[str, Any],
        speaker_info: dict[str, Any],
        session_id: int,
    ) -> None:
        audio = pyaudio.PyAudio()
        streams = []
        try:
            for source, info in (("mic", mic_info), ("speaker", speaker_info)):
                try:
                    stream = audio.open(
                        format=pyaudio.paInt16,
                        channels=max(1, min(2, int(info["maxInputChannels"]))),
                        rate=int(info["defaultSampleRate"]),
                        input=True,
                        input_device_index=int(info["index"]),
                        frames_per_buffer=1024,
                        stream_callback=self._conversation_audio_callback(
                            source,
                            int(info["defaultSampleRate"]),
                            max(1, min(2, int(info["maxInputChannels"]))),
                            session_id,
                        ),
                    )
                    stream.start_stream()
                    streams.append(stream)
                except Exception as exc:
                    self.event_queue.put(
                        ("conversation_status", f"Could not open {source}: {exc}", True)
                    )
            if not streams:
                self.event_queue.put(("conversation_failed", "No audio input could be opened"))
                return
            self.event_queue.put(("conversation_status", "Listening to mic + speaker", False))
            segmenters = {
                "mic": _AudioSegmenter("mic"),
                "speaker": _AudioSegmenter("speaker"),
            }
            while (
                not self.conversation_stop_event.is_set()
                and not self.shutdown_event.is_set()
                and session_id == self.conversation_session_id
            ):
                try:
                    source, raw, sample_rate, channels = self.conversation_capture_queue.get(
                        timeout=0.2
                    )
                except queue.Empty:
                    continue
                if (
                    self.conversation_turn_active.is_set()
                    or time.monotonic() < self.conversation_input_cooldown_until
                ):
                    segmenters[source].reset()
                    continue
                if source == "speaker" and self._tts_processing.is_set():
                    segmenters[source].reset()
                    continue
                samples = np.frombuffer(raw, dtype=np.int16)
                if channels > 1:
                    usable = samples[: samples.size - (samples.size % channels)]
                    samples = usable.reshape(-1, channels).mean(axis=1).astype(np.int16)
                started, utterance = segmenters[source].feed(samples, sample_rate)
                if utterance is not None:
                    converted = self._resample_for_stt(utterance, sample_rate)
                    self.conversation_utterance_generation += 1
                    generation = self.conversation_utterance_generation
                    self._drain_queue(self.conversation_utterance_queue)
                    try:
                        self.conversation_utterance_queue.put_nowait(
                            (session_id, generation, source, converted, time.time())
                        )
                    except queue.Full:
                        pass
        finally:
            for stream in streams:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            audio.terminate()

    def _conversation_audio_callback(
        self, source: str, sample_rate: int, channels: int, session_id: int
    ):
        def callback(in_data, _frame_count, _time_info, _status):
            if (
                self.conversation_mode_enabled
                and not self.conversation_stop_event.is_set()
                and session_id == self.conversation_session_id
            ):
                try:
                    self.conversation_capture_queue.put_nowait(
                        (source, in_data, sample_rate, channels)
                    )
                except queue.Full:
                    pass
            return (None, pyaudio.paContinue)

        return callback

    @staticmethod
    def _resample_for_stt(samples: np.ndarray, source_rate: int) -> np.ndarray:
        if source_rate != STT_SAMPLE_RATE:
            divisor = math.gcd(source_rate, STT_SAMPLE_RATE)
            samples = resample_poly(
                samples.astype(np.float32),
                STT_SAMPLE_RATE // divisor,
                source_rate // divisor,
            )
        else:
            samples = samples.astype(np.float32)
        return np.clip(samples / 32768.0, -1.0, 1.0).astype(np.float32)

    def _conversation_transcribe_loop(self, session_id: int) -> None:
        try:
            model = self._ensure_conversation_stt_model()
        except Exception as exc:
            self.event_queue.put(("conversation_failed", f"Speech recognition failed: {exc}"))
            return
        while not self.shutdown_event.is_set():
            if session_id != self.conversation_session_id:
                return
            if self.conversation_stop_event.is_set() and self.conversation_utterance_queue.empty():
                return
            try:
                queued_session, generation, source, audio, captured_at = (
                    self.conversation_utterance_queue.get(timeout=0.2)
                )
            except queue.Empty:
                continue
            if (
                not self.conversation_mode_enabled
                or queued_session != session_id
                or self.conversation_turn_active.is_set()
            ):
                continue
            context = " ".join(text for _, text in list(self.conversation_transcript_history)[-2:])
            try:
                segments, _info = model.transcribe(
                    audio,
                    language="tr",
                    beam_size=1,
                    best_of=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    initial_prompt=context or None,
                    vad_filter=False,
                )
                text = " ".join(segment.text.strip() for segment in segments).strip()
            except Exception as exc:
                self.event_queue.put(("conversation_status", f"STT error: {exc}", True))
                continue
            if generation != self.conversation_utterance_generation:
                continue
            text = self._clean_transcript(text)
            if not text or self._is_assistant_echo(text) or self._is_duplicate_transcript(source, text):
                continue
            self.conversation_transcript_history.append((source, text))
            label = "You (mic)" if source == "mic" else "Guest (speaker)"
            self.conversation_turn_active.set()
            self.event_queue.put(("voice_transcript", source, label, text, captured_at))

    def _ensure_conversation_stt_model(self):
        if self.conversation_stt_model is not None:
            return self.conversation_stt_model
        with self.conversation_stt_lock:
            if self.conversation_stt_model is None:
                self.event_queue.put(
                    ("conversation_status", "Loading local speech recognition...", False)
                )
                self.conversation_stt_model = WhisperModel(
                    STT_MODEL_NAME,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=max(4, min(10, os.cpu_count() or 4)),
                )
        return self.conversation_stt_model

    @staticmethod
    def _clean_transcript(text: str) -> str:
        text = unicodedata.normalize("NFKC", text or "")
        text = re.sub(r"\s+", " ", text).strip(" .")
        text = ConversationAudioMixin._collapse_repeated_words(text)
        if len(text) < 2 or not any(char.isalnum() for char in text):
            return ""
        lowered = text.casefold()
        hallucinations = {
            "altyazı m.k.",
            "altyazı",
            "izlediğiniz için teşekkür ederim",
            "abone olmayı unutmayın",
        }
        return "" if lowered in hallucinations else text[:700]

    @staticmethod
    def _collapse_repeated_words(text: str) -> str:
        words = text.split()
        if len(words) < 2:
            return text
        collapsed: list[str] = []
        keys: list[str] = []
        for word in words:
            key = re.sub(r"[^\w]", "", word.casefold())
            if key and keys and key == keys[-1]:
                continue
            collapsed.append(word)
            keys.append(key)

        for width in range(1, len(keys) // 2 + 1):
            pattern = keys[:width]
            if pattern and all(key == pattern[index % width] for index, key in enumerate(keys)):
                return " ".join(collapsed[:width]).strip(" .")
        return " ".join(collapsed)

    def _finish_conversation_turn(self, request_id: int | None = None) -> None:
        active_id = self.conversation_active_request_id
        if request_id is not None and request_id != active_id:
            return
        self.conversation_active_request_id = None
        self.conversation_turn_active.clear()
        self.conversation_utterance_generation += 1
        self.conversation_input_cooldown_until = time.monotonic() + 0.8
        self._drain_queue(self.conversation_capture_queue)
        self._drain_queue(self.conversation_utterance_queue)
        if self.conversation_mode_enabled:
            self.conversation_status_var.set("Listening to mic + speaker")

    def _is_assistant_echo(self, text: str) -> bool:
        normalized = self._normalized_transcript(text)
        if not normalized:
            return False
        incoming_tokens = set(normalized.split())
        for reply in list(self.voice_recent_assistant_texts):
            known = self._normalized_transcript(reply)
            if not known:
                continue
            similarity = SequenceMatcher(None, normalized, known).ratio()
            known_tokens = set(known.split())
            overlap = len(incoming_tokens & known_tokens) / max(1, len(incoming_tokens))
            if similarity >= 0.64 or (len(incoming_tokens) >= 3 and overlap >= 0.78):
                return True
        return False

    def _is_duplicate_transcript(self, source: str, text: str) -> bool:
        normalized = self._normalized_transcript(text)
        now = time.monotonic()
        previous = self.conversation_last_transcript.get(source)
        self.conversation_last_transcript[source] = (now, normalized)
        if not previous or now - previous[0] > 12.0:
            return False
        return SequenceMatcher(None, previous[1], normalized).ratio() >= 0.88

    @staticmethod
    def _normalized_transcript(text: str) -> str:
        return re.sub(r"[^\w\s]", "", text.casefold()).strip()

    def _cancel_chat_backlog_for_conversation(self) -> None:
        retained = []
        while True:
            try:
                request = self.model_queue.get_nowait()
            except queue.Empty:
                break
            if request[0] == 0:
                retained.append(request)
            else:
                self._skip_request(request[0], "voice conversation mode enabled")
        for request in retained:
            self.model_queue.put(request)

    def _apply_conversation_devices(self) -> None:
        was_running = self.conversation_mode_enabled
        if was_running:
            self._stop_conversation_mode()
        self._save_settings(announce=False)
        if was_running:
            self._start_conversation_mode()
        mic_name, speaker_name = self._conversation_device_names()
        self._set_live_status(
            f"Voice inputs saved: {mic_name} / {speaker_name}", is_error=False
        )
