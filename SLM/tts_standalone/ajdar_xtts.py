from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio

_original_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)


torch.load = _torch_load_compat

from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
PRO_LAB_MANIFEST = ARTIFACTS_DIR / "pro_lab" / "ajdar_finetune_manifest.json"
LEGACY_REFERENCE = ROOT_DIR / "ajdar-data.wav"
BIG_REFERENCE = ROOT_DIR / "ajdar-data-big.ogg"
REFERENCE_WAV = ARTIFACTS_DIR / "ajdar_reference.wav"
REFERENCE_META = ARTIFACTS_DIR / "ajdar_reference_meta.json"
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
TARGET_SAMPLE_RATE = 24_000
SILENCE_BETWEEN_CHUNKS_SECONDS = 0.08
PITCH_PRESETS = {
    "low": 0.92,
    "normal": 1.0,
    "high": 1.08,
}


@dataclass(frozen=True)
class VoiceChunk:
    source: Path
    start: float
    duration: float

    def as_dict(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "start": round(self.start, 3),
            "duration": round(self.duration, 3),
        }


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg was not found on PATH")
    return path


def ffplay_path() -> str:
    path = shutil.which("ffplay")
    if not path:
        raise RuntimeError("ffplay was not found on PATH")
    return path


def _probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(completed.stdout.strip())


def _run_ffmpeg(args: list[str]) -> None:
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", *args]
    subprocess.run(cmd, check=True)


def _extract_wav_segment(source: Path, start: float, duration: float, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
    )


def _detect_silences(source: Path) -> list[tuple[float, float]]:
    cmd = [
        ffmpeg_path(),
        "-hide_banner",
        "-i",
        str(source),
        "-af",
        "silencedetect=noise=-35dB:d=0.5",
        "-f",
        "null",
        "-",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    silences: list[tuple[float, float]] = []
    silence_start: float | None = None
    for line in completed.stderr.splitlines():
        match = re.search(r"silence_start: ([0-9.]+)", line)
        if match:
            silence_start = float(match.group(1))
            continue
        match = re.search(r"silence_end: ([0-9.]+)", line)
        if match and silence_start is not None:
            silences.append((silence_start, float(match.group(1))))
            silence_start = None
    return silences


def _voice_intervals(source: Path) -> list[tuple[float, float]]:
    duration = _probe_duration(source)
    silences = _detect_silences(source)
    if not silences:
        return [(0.0, duration)]

    intervals: list[tuple[float, float]] = []
    cursor = 0.0
    for silence_start, silence_end in silences:
        if silence_start > cursor + 0.35:
            intervals.append((cursor, silence_start))
        cursor = max(cursor, silence_end)
    if cursor < duration - 0.35:
        intervals.append((cursor, duration))
    return [(start, end) for start, end in intervals if end - start >= 2.5]


def _build_reference_chunks() -> tuple[list[VoiceChunk], list[dict[str, object]]]:
    temp_dir = ARTIFACTS_DIR / "_build"
    temp_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[VoiceChunk] = []
    meta: list[dict[str, object]] = []

    if LEGACY_REFERENCE.exists():
        legacy_duration = _probe_duration(LEGACY_REFERENCE)
        chunks.append(VoiceChunk(source=LEGACY_REFERENCE, start=0.0, duration=legacy_duration))
        meta.append({"kind": "legacy", "source": str(LEGACY_REFERENCE), "duration": round(legacy_duration, 3)})

    if BIG_REFERENCE.exists():
        intervals = _voice_intervals(BIG_REFERENCE)
        selected = 0
        for index, (start, end) in enumerate(intervals):
            if selected >= 2:
                break
            interval_duration = end - start
            if interval_duration < 4.0:
                continue
            chunk_duration = min(12.0, interval_duration)
            if interval_duration > 14.0:
                start = start + max(0.0, (interval_duration - chunk_duration) * 0.5)
            chunk = VoiceChunk(source=BIG_REFERENCE, start=start, duration=chunk_duration)
            chunks.append(chunk)
            meta.append(
                {
                    "kind": "big_ogg",
                    "source": str(BIG_REFERENCE),
                    "interval_index": index,
                    "start": round(start, 3),
                    "duration": round(chunk_duration, 3),
                }
            )
            selected += 1

    if not chunks and BIG_REFERENCE.exists():
        fallback_duration = min(45.0, _probe_duration(BIG_REFERENCE))
        chunks.append(VoiceChunk(source=BIG_REFERENCE, start=0.0, duration=fallback_duration))
        meta.append(
            {
                "kind": "fallback_big_ogg",
                "source": str(BIG_REFERENCE),
                "start": 0.0,
                "duration": round(fallback_duration, 3),
            }
        )

    return chunks, meta


def _concat_wavs(parts: list[Path], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as out_file:
        out_file.setnchannels(1)
        out_file.setsampwidth(2)
        out_file.setframerate(TARGET_SAMPLE_RATE)
        for index, part in enumerate(parts):
            with wave.open(str(part), "rb") as in_file:
                out_file.writeframes(in_file.readframes(in_file.getnframes()))
            if index != len(parts) - 1:
                silent_frames = int(TARGET_SAMPLE_RATE * SILENCE_BETWEEN_CHUNKS_SECONDS)
                out_file.writeframes(b"\x00\x00" * silent_frames)


def _apply_pitch_shift(source_path: Path, pitch_factor: float) -> None:
    if abs(pitch_factor - 1.0) < 1e-3:
        return
    if pitch_factor <= 0:
        raise ValueError("pitch_factor must be positive")
    temp_path = source_path.with_suffix(".pitch.wav")
    _run_ffmpeg(
        [
            "-y",
            "-i",
            str(source_path),
            "-af",
            f"asetrate={int(TARGET_SAMPLE_RATE * pitch_factor)},atempo={1.0 / pitch_factor:.6f},aresample={TARGET_SAMPLE_RATE}",
            str(temp_path),
        ]
    )
    temp_path.replace(source_path)


class AjdarXTTS:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: TTS | Xtts | None = None
        self.reference_path = REFERENCE_WAV
        self.finetuned_reference_path: Path | None = None
        self.mode = "zero-shot"
        self.finetuned_checkpoint: Path | None = None
        self.finetuned_config: Path | None = None
        self.finetuned_vocab: Path | None = None
        # Cached conditioning latents – computed once and reused every call.
        self._cond_latent = None
        self._cond_embedding = None
        self._cond_ref: str | None = None
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not PRO_LAB_MANIFEST.exists():
            return
        try:
            manifest = json.loads(PRO_LAB_MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            return
        checkpoint = manifest.get("fine_tuned_checkpoint")
        config_path = manifest.get("config_path")
        vocab_path = manifest.get("vocab_path")
        if checkpoint and config_path and vocab_path:
            checkpoint_path = Path(checkpoint)
            config_file = Path(config_path)
            vocab_file = Path(vocab_path)
            if checkpoint_path.exists() and config_file.exists() and vocab_file.exists():
                self.finetuned_checkpoint = checkpoint_path
                self.finetuned_config = config_file
                self.finetuned_vocab = vocab_file
                self.mode = "finetuned"
                speaker_ref = manifest.get("speaker_ref")
                if speaker_ref:
                    speaker_ref_path = Path(speaker_ref)
                    if speaker_ref_path.exists():
                        self.finetuned_reference_path = speaker_ref_path

    def ensure_reference(self, force: bool = False) -> Path:
        latest_source_mtime = 0.0
        for candidate in (LEGACY_REFERENCE, BIG_REFERENCE):
            if candidate.exists():
                latest_source_mtime = max(latest_source_mtime, candidate.stat().st_mtime)
        if (
            not force
            and self.reference_path.exists()
            and self.reference_path.stat().st_mtime >= latest_source_mtime
        ):
            return self.reference_path

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        chunks, meta = _build_reference_chunks()
        if not chunks:
            raise RuntimeError("No reference audio files were found")

        temp_dir = ARTIFACTS_DIR / "_build"
        temp_dir.mkdir(parents=True, exist_ok=True)
        rendered_parts: list[Path] = []
        for index, chunk in enumerate(chunks):
            rendered = temp_dir / f"chunk_{index:02d}.wav"
            _extract_wav_segment(chunk.source, chunk.start, chunk.duration, rendered)
            rendered_parts.append(rendered)

        _concat_wavs(rendered_parts, self.reference_path)
        REFERENCE_META.write_text(json.dumps({"chunks": meta}, indent=2), encoding="utf-8")
        return self.reference_path

    def load(self) -> TTS:
        if self.model is None:
            if self.finetuned_checkpoint and self.finetuned_config and self.finetuned_vocab:
                config = XttsConfig()
                config.load_json(str(self.finetuned_config))
                model = Xtts.init_from_config(config)
                model.load_checkpoint(
                    config,
                    checkpoint_dir=str(self.finetuned_checkpoint.parent),
                    checkpoint_path=str(self.finetuned_checkpoint),
                    vocab_path=str(self.finetuned_vocab),
                    use_deepspeed=False,
                )
                if torch.cuda.is_available():
                    model.cuda()
                self.model = model
                self.mode = "finetuned"
            else:
                self.model = TTS(MODEL_NAME)
                self.model.to(self.device)
                self.mode = "zero-shot"
        return self.model

    def synthesize(
        self,
        text: str,
        output_path: Path,
        language: str = "tr",
        temperature: float = 0.22,
        length_penalty: float = 1.0,
        repetition_penalty: float = 5.0,
        top_k: int = 20,
        top_p: float = 0.7,
        speed: float = 0.95,
        pitch_factor: float = 1.0,
    ) -> Path:
        clean_text = " ".join(text.strip().split())
        if not clean_text:
            raise ValueError("Text is empty")
        reference = self.finetuned_reference_path or self.ensure_reference()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model = self.load()
        if isinstance(model, Xtts):
            ref_key = str(reference)
            if self._cond_latent is None or self._cond_ref != ref_key:
                self._cond_latent, self._cond_embedding = model.get_conditioning_latents(
                    audio_path=ref_key,
                    gpt_cond_len=model.config.gpt_cond_len,
                    max_ref_length=model.config.max_ref_len,
                    sound_norm_refs=model.config.sound_norm_refs,
                )
                self._cond_ref = ref_key
            gpt_cond_latent, speaker_embedding = self._cond_latent, self._cond_embedding
            out = model.inference(
                text=clean_text,
                language=language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=temperature,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
                top_k=top_k,
                top_p=top_p,
                speed=speed,
                enable_text_splitting=True,
            )
            torchaudio.save(str(output_path), torch.tensor(out["wav"]).unsqueeze(0), TARGET_SAMPLE_RATE)
        else:
            model.tts_to_file(
                text=clean_text,
                speaker_wav=str(reference),
                language=language,
                file_path=str(output_path),
                speed=speed,
            )
        _apply_pitch_shift(output_path, float(pitch_factor))
        return output_path


def play_audio(path: Path) -> subprocess.Popen[str]:
    ffplay = ffplay_path()
    return subprocess.Popen(
        [ffplay, "-nodisp", "-autoexit", "-loglevel", "error", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
