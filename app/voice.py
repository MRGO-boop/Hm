"""Audio upload validation (declared type + magic-byte sniffing) and small helpers."""

from __future__ import annotations

import base64
from dataclasses import dataclass

from app.providers.base import SynthesizedAudio
from app.schemas import AudioPayload

# Declared Content-Type (without parameters) -> audio family.
ALLOWED_AUDIO_TYPES: dict[str, str] = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
}

# Audio family -> (file extension, canonical content type passed to STT).
_FAMILY_INFO: dict[str, tuple[str, str]] = {
    "webm": ("webm", "audio/webm"),
    "ogg": ("ogg", "audio/ogg"),
    "wav": ("wav", "audio/wav"),
    "mp3": ("mp3", "audio/mpeg"),
    "m4a": ("m4a", "audio/mp4"),
    "flac": ("flac", "audio/flac"),
}


@dataclass(frozen=True)
class ValidatedAudio:
    data: bytes
    extension: str
    content_type: str


class AudioValidationError(ValueError):
    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(code)
        self.code = code
        self.message = message
        self.status_code = status_code


def sniff_audio_family(data: bytes) -> str | None:
    """Return the audio family detected from magic bytes, or ``None``."""
    if len(data) < 4:
        return None
    if data[:4] == b"\x1a\x45\xdf\xa3":  # EBML container (WebM / Matroska)
        return "webm"
    if data[:4] == b"OggS":
        return "ogg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "mp3"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "m4a"
    return None


def validate_audio_upload(
    data: bytes, declared_content_type: str | None, *, max_bytes: int
) -> ValidatedAudio:
    """Validate size, declared content type and actual container bytes."""
    if not data:
        raise AudioValidationError(
            "empty_audio", "The recording is empty. Please record again.", 400
        )
    if len(data) > max_bytes:
        raise AudioValidationError(
            "audio_too_large",
            f"The recording is larger than the {max_bytes // (1024 * 1024)} MB limit.",
            413,
        )
    declared = (declared_content_type or "").split(";")[0].strip().lower()
    declared_family = ALLOWED_AUDIO_TYPES.get(declared)
    if declared_family is None:
        raise AudioValidationError(
            "unsupported_audio",
            "Unsupported audio format. Please record in a current browser using WebM, Ogg, WAV, MP3, M4A or FLAC audio.",
            415,
        )
    sniffed_family = sniff_audio_family(data)
    if sniffed_family is None or sniffed_family != declared_family:
        raise AudioValidationError(
            "unsupported_audio",
            "The uploaded file is not a supported audio recording (its content does not match its declared type).",
            415,
        )
    extension, canonical_type = _FAMILY_INFO[sniffed_family]
    return ValidatedAudio(data=data, extension=extension, content_type=canonical_type)


def to_audio_payload(audio: SynthesizedAudio) -> AudioPayload:
    return AudioPayload(
        mime_type=audio.mime_type,
        base64_data=base64.b64encode(audio.data).decode("ascii"),
    )
