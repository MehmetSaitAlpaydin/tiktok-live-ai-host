"""AudioMixin – all generated TTS synthesis and playback.

Sound-flow overview (read _audio_loop for the authoritative logic):

    Viewer sends "!question"
         │
         ▼
    _queue_tts(request_id, text)
         │  routes by voice mode
         ├─ ajdar ──► _ajdar_synth_queue  ──► _ajdar_synth_loop (dedicated CUDA thread)
         │                                          │ synthesises WAV
         │                                          ▼
         │                                    synth_ready_queue
         │
         └─ edge  ──► tts_queue  ──► _audio_loop (Priority 2)

    _audio_loop  runs forever on a single thread, checking in priority order:

        Priority 1 ── synth_ready_queue not empty?
                       └─ _play_reply(request_id, tmp_wav)
                              play reply
                              → fire tts_done event

        Priority 2 ── tts_queue not empty?  (edge TTS path)
                       └─ synthesise + play inline (blocks audio_loop)

"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
import unicodedata
import re
from pathlib import Path
from typing import Any

from app_constants import (
    AJDAR_PITCH_PRESETS,
    APPLIO_DIR,
    APPLIO_PYTHON,
    AjdarXTTS,
    EDGE_TTS_AVAILABLE,
    HOST_NAME,
    TTS_VOICE,
    RVC_AVAILABLE,
    RVC_MODEL_AVAILABILITY,
    RVC_MODELS,
    RVC_WORKER_PATH,
    XTTS_AVAILABLE,
    PANEL_ALT,
    TEXT_MAIN,
)


class AudioMixin:
    """Mixin providing the complete audio/TTS system.

    Expects the host class to have these attributes set in __init__:
        tts_enabled, voice_mode, voice_available,
        audio_process, ajdar_engine, ajdar_engine_lock,
        tts_queue, synth_ready_queue, _ajdar_synth_queue,
        _tts_processing, model_busy, event_queue,
        tts_status_var, voice_mode_var,
        xtts_temperature_var, xtts_top_p_var, xtts_top_k_var,
        xtts_repetition_penalty_var, xtts_length_penalty_var,
        xtts_speed_var, xtts_pitch_var,
        voice_warmup_thread, current_speaking_request_id,
        tts_button (optional, set by UI builder)
    """

    # ── Voice-mode helpers ────────────────────────────────────────────────────

    def _voice_mode_label(self) -> str:
        if self.voice_mode == "ajdar":
            return "Mode: Ajdar XTTS"
        if self.voice_mode == "rvc":
            return "Mode: Ajdar RVC Big 100"
        if self.voice_mode == "rvc_20m":
            return "Mode: Ajdar RVC 20m (old)"
        return "Mode: Default voice"

    def _refresh_voice_ui(self) -> None:
        if self.tts_enabled:
            self.tts_status_var.set("Voice ON")
            if hasattr(self, "tts_button"):
                self.tts_button.config(
                    text="Voice ON", bg="#0f766e", fg="white", activebackground="#115e59"
                )
        else:
            self.tts_status_var.set(
                "Voice OFF" if self.voice_available else "Voice unavailable"
            )
            if hasattr(self, "tts_button"):
                self.tts_button.config(
                    text="Voice OFF" if self.voice_available else "Voice N/A",
                    bg=PANEL_ALT,
                    fg=TEXT_MAIN,
                    activebackground="#1b3151",
                )
        self.voice_mode_var.set(self._voice_mode_label())

    def _current_tts_options(self) -> dict[str, Any]:
        pitch_name = self.xtts_pitch_var.get().strip().lower()
        return {
            "mode": self.voice_mode,
            "temperature": float(self.xtts_temperature_var.get()),
            "top_p": float(self.xtts_top_p_var.get()),
            "top_k": int(self.xtts_top_k_var.get()),
            "repetition_penalty": float(self.xtts_repetition_penalty_var.get()),
            "length_penalty": float(self.xtts_length_penalty_var.get()),
            "speed": float(self.xtts_speed_var.get()),
            "pitch_factor": AJDAR_PITCH_PRESETS.get(pitch_name, 1.0),
            "pitch_label": self.xtts_pitch_var.get().strip() or "Normal",
            "rvc_pitch": {"low": -2, "normal": 0, "high": 2}.get(pitch_name, 0),
            "rvc_index_rate": 0.70,
        }

    def _ensure_ajdar_engine(self) -> Any:
        if not XTTS_AVAILABLE or AjdarXTTS is None:
            raise RuntimeError("Ajdar XTTS is unavailable")
        with self.ajdar_engine_lock:
            if self.ajdar_engine is None:
                self.ajdar_engine = AjdarXTTS()
                self.ajdar_engine.ensure_reference()
                self.ajdar_engine.load()
        return self.ajdar_engine

    # ── Toggle / settings helpers ─────────────────────────────────────────────

    def _toggle_tts(self) -> None:
        if not self.voice_available:
            self._set_live_status("No voice engine is available", is_error=True)
            return
        self.tts_enabled = not self.tts_enabled
        if self.tts_enabled:
            self._refresh_voice_ui()
            self._maybe_prewarm_voice()
            self._set_live_status("Voice playback enabled", is_error=False)
            return
        self._refresh_voice_ui()
        self._stop_current_tts()
        self._drain_queue(self.tts_queue)
        self._drain_queue(self._ajdar_synth_queue)
        self.voice_synthesis_pending.clear()
        for request_id, item in list(self.cards.items()):
            if item.status == "voicing":
                self._reveal_reply_after_voice(request_id)
        self._set_live_status("Voice playback disabled", is_error=False)

    def _is_tts_cancelled(self, request_id: int | None) -> bool:
        if request_id is None:
            return False
        with self.tts_cancel_lock:
            return request_id in self.cancelled_tts_requests

    def _complete_cancelled_tts(self, request_id: int) -> None:
        with self.tts_cancel_lock:
            self.cancelled_tts_requests.discard(request_id)

    def _interrupt_voice_output(self) -> None:
        """Stop current speech and discard older queued speech for barge-in."""
        cancelled: set[int] = set()
        for request_id in (
            self.current_speaking_request_id,
            self.current_synth_request_id,
        ):
            if request_id is not None:
                cancelled.add(request_id)

        while True:
            try:
                request_id, _text, _options = self.tts_queue.get_nowait()
            except queue.Empty:
                break
            cancelled.add(request_id)
        while True:
            try:
                request_id, _text, _options = self._ajdar_synth_queue.get_nowait()
            except queue.Empty:
                break
            cancelled.add(request_id)
        while True:
            try:
                request_id, tmp_path = self.synth_ready_queue.get_nowait()
            except queue.Empty:
                break
            cancelled.add(request_id)
            Path(tmp_path).unlink(missing_ok=True)

        with self.tts_cancel_lock:
            self.cancelled_tts_requests.update(cancelled)
        self.voice_synthesis_pending.clear()
        self._stop_current_tts()
        if self.current_synth_request_id is not None and self.voice_mode.startswith("rvc"):
            self._stop_rvc_worker()
        for request_id in cancelled:
            if request_id not in {
                self.current_speaking_request_id,
                self.current_synth_request_id,
            }:
                self.event_queue.put(("tts_done", request_id))
                self._complete_cancelled_tts(request_id)

    def _apply_voice_settings(self, save: bool) -> None:
        selected = self.voice_mode_choice_var.get().strip().lower()
        if "rvc" in selected:
            selected_mode = "rvc_20m" if "20m" in selected else "rvc"
            if not RVC_MODEL_AVAILABILITY[selected_mode] or not EDGE_TTS_AVAILABLE:
                self.voice_mode = "edge"
                self.voice_mode_choice_var.set("Default voice")
                self._set_live_status("Selected Ajdar RVC model is unavailable", is_error=True)
            else:
                self.voice_mode = selected_mode
                self._maybe_prewarm_voice()
        elif selected.startswith("ajdar"):
            if not XTTS_AVAILABLE:
                self.voice_mode = "edge"
                self.voice_mode_choice_var.set("Default voice")
                self._set_live_status("Ajdar XTTS is unavailable on this machine", is_error=True)
            else:
                self.voice_mode = "ajdar"
                self._maybe_prewarm_voice()
        else:
            self.voice_mode = "edge"
        if not self.voice_mode.startswith("rvc"):
            self._stop_rvc_worker()
        self._refresh_voice_ui()
        if save:
            self._save_settings(announce=False)
            self._set_live_status(f"{self._voice_mode_label()} saved", is_error=False)
        else:
            self._set_live_status(f"{self._voice_mode_label()} applied", is_error=False)

    def _test_voice_from_settings(self) -> None:
        self._apply_voice_settings(save=False)
        if not self.voice_available:
            self._set_live_status("No voice engine is available", is_error=True)
            return
        if not self.tts_enabled:
            self.tts_enabled = True
            self._refresh_voice_ui()
        demo = f"Merhaba, ben {HOST_NAME}. Bu bir ses testi."
        self._queue_tts(0, demo)
        self._set_live_status(f"Testing {self._voice_mode_label()[6:]}...", is_error=False)

    # ── Entry point: queue text for synthesis ─────────────────────────────────

    def _queue_tts(self, request_id: int, text: str) -> None:
        """Sanitise *text* and route it to the appropriate synthesis queue."""
        if not self.tts_enabled or self._is_tts_cancelled(request_id):
            return
        spoken = self._sanitize_tts_text(text)
        if not spoken:
            if self._ajdar_synth_queue.empty():
                self.voice_synthesis_pending.clear()
            self.event_queue.put(("tts_done", request_id))
            return
        spoken = self._prepare_spoken_text(spoken)
        opts = self._current_tts_options()
        if str(opts.get("mode", "edge")) in {"ajdar", "rvc", "rvc_20m"}:
            self.voice_synthesis_pending.set()
            self._ajdar_synth_queue.put((request_id, spoken, opts))
        else:
            self.tts_queue.put((request_id, spoken, opts))

    def _model_has_priority(self) -> bool:
        model_lock = getattr(self, "model_call_lock", None)
        ambient_queue = getattr(self, "ambient_model_queue", None)
        return (
            self.model_busy.is_set()
            or not self.voice_model_queue.empty()
            or not self.model_queue.empty()
            or (ambient_queue is not None and not ambient_queue.empty())
            or (model_lock is not None and model_lock.locked())
        )

    def _model_is_running(self) -> bool:
        model_lock = getattr(self, "model_call_lock", None)
        return (
            self.model_busy.is_set()
            or (model_lock is not None and model_lock.locked())
        )

    # ── Main audio thread ─────────────────────────────────────────────────────

    def _audio_loop(self) -> None:
        """Play generated audio in priority order every 100 ms.

        1. synth_ready_queue  – a synthesised Ajdar reply is waiting → play it NOW
        2. tts_queue          – an edge-TTS request is waiting → synthesise + play
        """
        time.sleep(5.0)  # let the app finish initialising

        while not self.shutdown_event.is_set():
            time.sleep(0.1)

            # ── Priority 1: synthesised Ajdar reply is ready ──────────────
            try:
                request_id, tmp_path = self.synth_ready_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                if self._is_tts_cancelled(request_id):
                    Path(tmp_path).unlink(missing_ok=True)
                    self._complete_cancelled_tts(request_id)
                    self.event_queue.put(("tts_done", request_id))
                    continue
                self._play_reply(request_id, tmp_path)
                continue

            if not self.tts_enabled:
                continue

            # ── Priority 2: edge / other TTS queued by the app ────────────
            try:
                request_id, text, options = self.tts_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                if self._is_tts_cancelled(request_id):
                    self._complete_cancelled_tts(request_id)
                    self.event_queue.put(("tts_done", request_id))
                    continue
                mode = str(options.get("mode", "edge"))
                if mode in {"ajdar", "rvc", "rvc_20m"}:
                    # shouldn't normally happen, but forward to synth thread
                    self._ajdar_synth_queue.put((request_id, text, options))
                else:
                    self._tts_processing.set()
                    self.current_speaking_request_id = request_id
                    try:
                        self.event_queue.put(("system", "Default voice is generating audio..."))
                        self._speak_text(text, options, request_id=request_id)
                    except Exception as exc:
                        self.event_queue.put(("system", f"Voice error: {exc}"))
                    finally:
                        self._tts_processing.clear()
                        if self.current_speaking_request_id == request_id:
                            self.current_speaking_request_id = None
                        self._complete_cancelled_tts(request_id)
                        self.event_queue.put(("tts_done", request_id))
                continue

    # ── Reply playback ────────────────────────────────────────────────────────

    def _play_reply(self, request_id: int, tmp_path: str) -> None:
        """Play a generated viewer or stream reply.

        Sequence:
            1. _stop_current_tts()          – stop any interrupted playback
            2. synthesised reply .wav       - viewer name + AI response
            3. fire tts_done event          - UI updates card styling
        """
        self._stop_current_tts()
        self._tts_processing.set()
        self.current_speaking_request_id = request_id
        try:
            if self.tts_enabled:
                self._play_audio_file(tmp_path, request_id=request_id)
        except Exception as exc:
            self.event_queue.put(("system", f"Voice error: {exc}"))
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            self._tts_processing.clear()
            if self.current_speaking_request_id == request_id:
                self.current_speaking_request_id = None
            self._complete_cancelled_tts(request_id)
            self.event_queue.put(("tts_done", request_id))

    # ── Dedicated XTTS synthesis thread ──────────────────────────────────────

    def _ajdar_synth_loop(self) -> None:
        """Always-alive XTTS synthesis thread.

        Keeps one stable OS thread → one stable CUDA context (required on
        Windows to avoid context destruction between synthesis calls).

        Reads from _ajdar_synth_queue, writes results to synth_ready_queue
        where _audio_loop picks them up as Priority 1.
        """
        while True:
            request_id, text, options = self._ajdar_synth_queue.get()
            self.current_synth_request_id = request_id
            try:
                while self._model_is_running():
                    time.sleep(0.05)
                if not self.tts_enabled:
                    self.event_queue.put(("tts_done", request_id))
                    continue
                mode = str(options.get("mode", "ajdar"))
                if mode.startswith("rvc"):
                    self.event_queue.put(("system", "Ajdar RVC is converting audio..."))
                    tmp = self._synthesize_rvc(text, options)
                else:
                    self.event_queue.put(("system", "Ajdar XTTS is generating audio..."))
                    tmp = self._synthesize_ajdar(text, options)
                if self._is_tts_cancelled(request_id):
                    Path(tmp).unlink(missing_ok=True)
                    self._complete_cancelled_tts(request_id)
                    self.event_queue.put(("tts_done", request_id))
                else:
                    self.synth_ready_queue.put((request_id, tmp))
            except Exception as exc:
                if not self._is_tts_cancelled(request_id):
                    self.event_queue.put(("system", f"Voice error: {exc}"))
                self._complete_cancelled_tts(request_id)
                self.event_queue.put(("tts_done", request_id))
            finally:
                if self.current_synth_request_id == request_id:
                    self.current_synth_request_id = None
                if self._ajdar_synth_queue.empty():
                    self.voice_synthesis_pending.clear()

    def _synthesize_ajdar(self, text: str, options: dict[str, Any]) -> str:
        """Synthesise *text* with XTTS and return the temp .wav path (caller deletes)."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            tmp = f.name
        try:
            engine = self._ensure_ajdar_engine()
            engine.synthesize(
                text,
                Path(tmp),
                language="tr",
                temperature=float(options.get("temperature", 0.22)),
                length_penalty=float(options.get("length_penalty", 1.0)),
                repetition_penalty=float(options.get("repetition_penalty", 5.0)),
                top_k=int(options.get("top_k", 20)),
                top_p=float(options.get("top_p", 0.7)),
                speed=float(options.get("speed", 0.95)),
                pitch_factor=float(options.get("pitch_factor", 1.0)),
            )
            if not os.path.exists(tmp) or os.path.getsize(tmp) < 4096:
                raise RuntimeError("Ajdar XTTS did not produce a playable audio file")
            return tmp
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _synthesize_rvc(self, text: str, options: dict[str, Any]) -> str:
        """Generate Turkish source speech, then convert it with the Applio model."""
        model_key = str(options.get("mode", "rvc"))
        if not RVC_MODEL_AVAILABILITY.get(model_key, False) or not EDGE_TTS_AVAILABLE:
            raise RuntimeError("Selected Ajdar RVC model is unavailable")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as source_file:
            source_path = source_file.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as output_file:
            output_path = output_file.name
        try:
            asyncio.run(self._generate_tts_file(text, source_path))
            if not os.path.exists(source_path) or os.path.getsize(source_path) < 1024:
                raise RuntimeError("RVC source voice generation failed")
            self._convert_with_rvc(source_path, output_path, options)
            if not os.path.exists(output_path) or os.path.getsize(output_path) < 4096:
                raise RuntimeError("Ajdar RVC did not produce a playable audio file")
            return output_path
        except Exception:
            Path(output_path).unlink(missing_ok=True)
            raise
        finally:
            Path(source_path).unlink(missing_ok=True)

    def _convert_with_rvc(
        self,
        input_path: str,
        output_path: str,
        options: dict[str, Any],
    ) -> None:
        model_key = str(options.get("mode", "rvc"))
        self._ensure_rvc_worker(model_key)
        job_id = str(time.time_ns())
        request = {
            "id": job_id,
            "input_path": input_path,
            "output_path": output_path,
            "pitch": int(options.get("rvc_pitch", 0)),
            "index_rate": float(options.get("rvc_index_rate", 0.70)),
        }
        with self.rvc_process_lock:
            process = self.rvc_process
            if process is None or process.poll() is not None or process.stdin is None:
                raise RuntimeError("Applio RVC worker stopped unexpectedly")
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            deadline = time.monotonic() + 180.0
            while time.monotonic() < deadline and not self.shutdown_event.is_set():
                try:
                    line = self.rvc_output_queue.get(timeout=0.25)
                except queue.Empty:
                    if process.poll() is not None:
                        raise RuntimeError("Applio RVC worker exited during conversion")
                    continue
                if not line.startswith("RVC_RESULT "):
                    continue
                result = json.loads(line[len("RVC_RESULT "):])
                if str(result.get("id")) != job_id:
                    continue
                if not result.get("ok"):
                    raise RuntimeError(str(result.get("error", "RVC conversion failed")))
                self.rvc_model_warmed = True
                return
        self._stop_rvc_worker()
        raise RuntimeError("Applio RVC conversion timed out")

    def _ensure_rvc_worker(self, model_key: str = "rvc") -> None:
        if not RVC_MODEL_AVAILABILITY.get(model_key, False):
            raise RuntimeError(f"RVC model is unavailable: {model_key}")
        process = self.rvc_process
        if (
            process is not None
            and process.poll() is None
            and self.rvc_worker_ready.is_set()
            and self.rvc_worker_model == model_key
        ):
            return
        with self.rvc_process_lock:
            process = self.rvc_process
            if (
                process is None
                or process.poll() is not None
                or self.rvc_worker_model != model_key
            ):
                self._stop_rvc_worker()
                self.rvc_worker_ready.clear()
                self._drain_queue(self.rvc_output_queue)
                model_path, index_path = RVC_MODELS[model_key]
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                process = subprocess.Popen(
                    [
                        str(APPLIO_PYTHON), "-u", str(RVC_WORKER_PATH),
                        "--applio-dir", str(APPLIO_DIR),
                        "--model", str(model_path),
                        "--index", str(index_path),
                    ],
                    cwd=str(APPLIO_DIR),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                self.rvc_process = process
                self.rvc_worker_model = model_key
                self.rvc_reader_thread = threading.Thread(
                    target=self._read_rvc_output,
                    args=(process,),
                    name="rvc-output",
                    daemon=True,
                )
                self.rvc_reader_thread.start()

        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline and not self.shutdown_event.is_set():
            if self.rvc_worker_ready.wait(timeout=0.1):
                return
            if process.poll() is not None:
                break
        self._stop_rvc_worker()
        raise RuntimeError("Applio RVC worker failed to start")

    def _read_rvc_output(self, process: subprocess.Popen[str]) -> None:
        if process.stdout is None:
            return
        for raw_line in process.stdout:
            line = raw_line.strip()
            if line.startswith("RVC_READY "):
                try:
                    ready = json.loads(line[len("RVC_READY "):])
                except json.JSONDecodeError:
                    ready = {}
                if ready.get("ok"):
                    self.rvc_worker_ready.set()
            self.rvc_output_queue.put(line)

    def _stop_rvc_worker(self) -> None:
        process = self.rvc_process
        self.rvc_process = None
        self.rvc_worker_model = None
        self.rvc_worker_ready.clear()
        self.rvc_model_warmed = False
        if process is None:
            return
        try:
            if process.poll() is None:
                if process.stdin is not None:
                    process.stdin.write('{"command":"shutdown"}\n')
                    process.stdin.flush()
                process.wait(timeout=2.0)
        except Exception:
            try:
                process.terminate()
                process.wait(timeout=2.0)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass

    # ── Edge-TTS inline synthesise + play (used by Priority 2 path) ──────────

    def _speak_text(
        self,
        text: str,
        options: dict[str, Any],
        request_id: int | None = None,
    ) -> None:
        mode = str(options.get("mode", "edge"))
        if mode == "file":
            if os.path.exists(text):
                self._play_audio_file(text, request_id=request_id)
            return
        suffix = ".wav" if mode == "ajdar" else ".mp3"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
        try:
            if mode == "ajdar":
                engine = self._ensure_ajdar_engine()
                engine.synthesize(
                    text,
                    Path(temp_path),
                    language="tr",
                    temperature=float(options.get("temperature", 0.22)),
                    length_penalty=float(options.get("length_penalty", 1.0)),
                    repetition_penalty=float(options.get("repetition_penalty", 5.0)),
                    top_k=int(options.get("top_k", 20)),
                    top_p=float(options.get("top_p", 0.7)),
                    speed=float(options.get("speed", 0.95)),
                    pitch_factor=float(options.get("pitch_factor", 1.0)),
                )
                if not os.path.exists(temp_path) or os.path.getsize(temp_path) < 4096:
                    raise RuntimeError("Ajdar XTTS did not produce a playable audio file")
            else:
                if not EDGE_TTS_AVAILABLE:
                    raise RuntimeError("Default voice is unavailable")
                asyncio.run(self._generate_tts_file(text, temp_path))
                if not os.path.exists(temp_path) or os.path.getsize(temp_path) < 1024:
                    raise RuntimeError("Default voice did not produce a playable audio file")
            if not self.tts_enabled:
                return
            self._play_audio_file(temp_path, request_id=request_id)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    async def _generate_tts_file(self, text: str, output_path: str) -> None:
        """Use edge-tts to write an MP3 to *output_path*."""
        import edge_tts as _edge
        communicator = _edge.Communicate(text=text, voice=TTS_VOICE)
        await communicator.save(output_path)

    # ── Low-level playback helpers ────────────────────────────────────────────

    def _stop_current_tts(self) -> None:
        """Terminate the currently running ffplay process (if any)."""
        process = self.audio_process
        self.audio_process = None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=1.0)
        except Exception:
            pass

    def _play_audio_file(self, path: str, request_id: int | None = None) -> None:
        """Launch ffplay and block until playback finishes or TTS is disabled."""
        if self.shutdown_event.is_set() or not self.tts_enabled:
            return
        if self._is_tts_cancelled(request_id):
            return
        self._stop_current_tts()
        if self.shutdown_event.is_set() or not self.tts_enabled:
            return
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        process = subprocess.Popen(
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self.audio_process = process
        if request_id is not None:
            self.event_queue.put(("tts_start", request_id))
        while process.poll() is None:
            if not self.tts_enabled or self.shutdown_event.is_set():
                process.terminate()
                break
            time.sleep(0.1)
        try:
            process.wait(timeout=1.0)
        except Exception:
            pass
        if self.audio_process is process:
            self.audio_process = None

    def _maybe_prewarm_voice(self) -> None:
        if self.voice_mode == "ajdar" and not XTTS_AVAILABLE:
            return
        if self.voice_mode.startswith("rvc") and not RVC_MODEL_AVAILABILITY.get(
            self.voice_mode, False
        ):
            return
        if self.voice_mode not in {"ajdar", "rvc", "rvc_20m"}:
            return
        if self.voice_warmup_thread is not None and self.voice_warmup_thread.is_alive():
            return

        def _worker() -> None:
            try:
                if self.voice_mode.startswith("rvc"):
                    if not self.rvc_model_warmed:
                        warm_path = self._synthesize_rvc(
                            "Merhaba, yeni ses modeli hazir.",
                            {
                                "mode": self.voice_mode,
                                "rvc_pitch": 0,
                                "rvc_index_rate": 0.70,
                            },
                        )
                        Path(warm_path).unlink(missing_ok=True)
                    self.event_queue.put(("system", "Ajdar RVC model ready"))
                else:
                    engine = self._ensure_ajdar_engine()
                    self.event_queue.put(("system", f"Ajdar voice ready ({engine.mode})"))
            except Exception as exc:
                self.event_queue.put(("system", f"Ajdar voice warmup failed: {exc}"))

        self.voice_warmup_thread = threading.Thread(target=_worker, daemon=True)
        self.voice_warmup_thread.start()

    # ── Queue utility ─────────────────────────────────────────────────────────

    @staticmethod
    def _drain_queue(target_queue: "queue.Queue[Any]") -> None:
        while True:
            try:
                target_queue.get_nowait()
            except queue.Empty:
                break

    # ── Text sanitisers ───────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_tts_text(text: str) -> str:
        if not text:
            return ""
        sanitized = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        sanitized = re.sub(r"https?://\S+", "", sanitized)
        sanitized = re.sub(r"[@#][\w_]+", "", sanitized)
        sanitized = re.sub(r"[:;=8xX]['\-^]?[)(DPp/\\|]+", "", sanitized)
        sanitized = "".join(
            char for char in sanitized
            if unicodedata.category(char) not in {"So", "Sk", "Cs", "Co", "Cn"}
        )
        sanitized = re.sub(r"[^\w\s.,!?;:'\"()\-/%]", " ", sanitized, flags=re.UNICODE)
        sanitized = re.sub(r"\?{2,}", " ", sanitized)
        sanitized = re.sub(r"\s+", " ", sanitized).strip()
        return sanitized

    @staticmethod
    def _prepare_spoken_text(text: str) -> str:
        if not text:
            return ""
        spoken = text.strip()
        spoken = re.sub(r"([!?])[!?]+", r"\1", spoken)
        spoken = re.sub(r"\.{2,}", ".", spoken)
        spoken = re.sub(r"\s+", " ", spoken).strip()

        return spoken
