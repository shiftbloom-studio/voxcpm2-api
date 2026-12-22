from __future__ import annotations

import base64
import io
import wave
from typing import Any

import numpy as np


def to_numpy_audio(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()

    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        raise ValueError("Audio output must contain at least one sample")
    if array.ndim > 1:
        array = array.reshape(-1)
    return np.clip(array, -1.0, 1.0)


def waveform_to_wav_bytes(waveform: Any, sample_rate: int) -> bytes:
    pcm = np.int16(to_numpy_audio(waveform) * 32767)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


# Content types as OpenAI sends them. "opus" is Opus in an Ogg container.
SPEECH_MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
_SOUNDFILE_FORMATS = {
    "mp3": ("MP3", "MPEG_LAYER_III"),
    "opus": ("OGG", "OPUS"),
    "flac": ("FLAC", "PCM_16"),
}
_CODEC_SAMPLE_RATES = {
    "mp3": {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000},
    "opus": {8000, 12000, 16000, 24000, 48000},
}
# Raw PCM has no header; OpenAI clients play it as 24 kHz.
_OPENAI_PCM_SAMPLE_RATE = 24000


class EncoderUnavailableError(RuntimeError):
    """libsndfile is missing, so compressed formats cannot be written."""


def ensure_encoder(audio_format: str) -> None:
    if audio_format not in _SOUNDFILE_FORMATS:
        return
    try:
        import soundfile  # noqa: F401
    except (ImportError, OSError) as exc:
        raise EncoderUnavailableError(
            f"{audio_format} needs the soundfile package with libsndfile. Use wav or pcm instead."
        ) from exc


def resample(waveform: Any, source_rate: int, target_rate: int) -> np.ndarray:
    """Band-limited resampling of a complete clip in the frequency domain."""
    samples = to_numpy_audio(waveform)
    if source_rate == target_rate or samples.size == 0:
        return samples
    # Whole seconds keep the length ratio exact; the silent tail absorbs the wrap-around.
    seconds = samples.size // source_rate + 2
    spectrum = np.fft.rfft(samples, seconds * source_rate)
    resampled = np.fft.irfft(spectrum, seconds * target_rate) * (target_rate / source_rate)
    length = round(samples.size * target_rate / source_rate)
    return np.clip(resampled[:length], -1.0, 1.0).astype(np.float32)


def encode_speech(waveform: Any, sample_rate: int, audio_format: str) -> bytes:
    """Encode a complete clip in one of the ``SPEECH_MEDIA_TYPES`` formats."""
    if audio_format == "wav":
        return waveform_to_wav_bytes(waveform, sample_rate)
    if audio_format == "pcm":
        samples = resample(waveform, sample_rate, _OPENAI_PCM_SAMPLE_RATE)
        return (samples * 32767).astype("<i2").tobytes()

    ensure_encoder(audio_format)
    import soundfile

    container, subtype = _SOUNDFILE_FORMATS[audio_format]
    samples = to_numpy_audio(waveform)
    supported_rates = _CODEC_SAMPLE_RATES.get(audio_format)
    if supported_rates and sample_rate not in supported_rates:
        samples = resample(samples, sample_rate, 48000)
        sample_rate = 48000
    buffer = io.BytesIO()
    with soundfile.SoundFile(
        buffer, "w", samplerate=sample_rate, channels=1, format=container, subtype=subtype
    ) as sound_file:
        # libsndfile can overflow its stack when an Ogg clip is written in one call.
        for start in range(0, samples.size, sample_rate):
            sound_file.write(samples[start : start + sample_rate])
    return buffer.getvalue()


def waveform_to_base64(waveform: Any, sample_rate: int) -> str:
    return base64.b64encode(waveform_to_wav_bytes(waveform, sample_rate)).decode("ascii")


def decode_base64_audio(b64: str) -> bytes:
    """Decode a base64-encoded audio blob back to raw bytes."""
    try:
        return base64.b64decode(b64, validate=True)
    except Exception as exc:
        raise ValueError("audio_base64 must be valid base64-encoded audio data") from exc


def waveform_chunk_to_base64(waveform: Any, chunk_format: str, sample_rate: int) -> str:
    if chunk_format == "wav":
        payload = waveform_to_wav_bytes(waveform, sample_rate)
    else:
        payload = np.int16(to_numpy_audio(waveform) * 32767).tobytes()
    return base64.b64encode(payload).decode("ascii")
