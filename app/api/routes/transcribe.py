import io
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

import soundfile as sf
import soxr
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, field_validator
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError, PostProcessingError

MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
SAMPLE_RATE = 16_000
YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}

router = APIRouter(tags=["Transcription"])


@dataclass
class TranscriptionResult:
    text: str
    words: list[dict[str, Any]] | None = None


class YouTubeTranscriptionRequest(BaseModel):
    youtube_url: str
    language: str = "en"

    @field_validator("youtube_url")
    @classmethod
    def validate_youtube_url(cls, value: str) -> str:
        value = value.strip()
        try:
            parsed_url = urlsplit(value)
            port = parsed_url.port
        except ValueError as error:
            raise ValueError("Provide a valid HTTPS YouTube video URL.") from error

        if (
            parsed_url.scheme != "https"
            or parsed_url.hostname not in YOUTUBE_HOSTS
            or parsed_url.username is not None
            or parsed_url.password is not None
            or port not in (None, 443)
        ):
            raise ValueError("Provide a valid HTTPS YouTube video URL.")
        return value


@lru_cache(maxsize=1)
def load_transcriber() -> tuple[Any, Any]:
    cache_dir = os.environ.get("HF_HOME")
    if not cache_dir and Path("/volume1/web/ai-assistant/backend").is_dir():
        cache_dir = "/volume1/web/ai-assistant/backend/huggingface-cache"
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=cache_dir)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID, device_map="auto", cache_dir=cache_dir
    )
    return processor, model


def transcribe_audio(
    audio_data: bytes, timestamps: bool, language: str
) -> TranscriptionResult:
    try:
        audio, sample_rate = sf.read(io.BytesIO(audio_data), dtype="float32")
    except (sf.LibsndfileError, ValueError) as error:
        raise ValueError("Audio must be a supported, non-empty audio file.") from error

    if audio.size == 0:
        raise ValueError("Audio must be a supported, non-empty audio file.")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError("Audio must have one or two channels.")

    if sample_rate != SAMPLE_RATE:
        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE)

    processor, model = load_transcriber()
    inputs = processor.apply_transcription_request(audio, language=language).to(
        model.device, dtype=model.dtype
    )

    if timestamps:
        outputs = model.generate(**inputs, return_alignment_logits=True)
    else:
        outputs = model.generate(**inputs)

    transcripts = processor.decode(
        outputs.sequences,
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    if not timestamps:
        return TranscriptionResult(text=transcripts[0])

    aligned_transcripts = processor.align_word_timestamps(
        transcripts,
        outputs.alignment_logits,
        inputs["attention_mask"],
        language=language,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    return TranscriptionResult(
        text=aligned_transcripts[0]["text"],
        words=aligned_transcripts[0]["chunks"],
    )


def download_youtube_audio(youtube_url: str) -> bytes:
    with TemporaryDirectory(prefix="youtube-transcription-") as temporary_directory:
        audio_path = Path(temporary_directory) / "audio.wav"
        options = {
            "format": "bestaudio/best",
            "outtmpl": str(Path(temporary_directory) / "audio.%(ext)s"),
            "postprocessors": [
                {"key": "FFmpegExtractAudio", "preferredcodec": "wav"}
            ],
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": 30,
        }

        with YoutubeDL(options) as youtube_dl:
            youtube_dl.download([youtube_url])

        if not audio_path.is_file():
            raise DownloadError("yt-dlp did not create the expected WAV audio file.")
        return audio_path.read_bytes()


@router.post("/transcribe", response_model=None)
def transcribe(
    audio: UploadFile = File(...),
    timestamps: bool = Form(False),
    language: str = Form("en"),
) -> str | list[dict[str, Any]]:
    audio_data = audio.file.read()
    if not audio_data:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    try:
        transcription = transcribe_audio(audio_data, timestamps, language)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if timestamps:
        if transcription.words is None:
            raise RuntimeError("Word alignment was requested but no words were returned.")
        return transcription.words
    return transcription.text


@router.post("/transcribe/youtube", response_model=None)
def transcribe_youtube(request: YouTubeTranscriptionRequest) -> dict[str, Any]:
    try:
        audio_data = download_youtube_audio(request.youtube_url)
    except (DownloadError, PostProcessingError) as error:
        raise HTTPException(
            status_code=422,
            detail=(
                "Could not download or extract audio from this YouTube video. "
                "Confirm it is available and that ffmpeg is installed."
            ),
        ) from error

    try:
        transcription = transcribe_audio(
            audio_data, timestamps=True, language=request.language
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if transcription.words is None:
        raise RuntimeError("Word alignment was requested but no words were returned.")
    return {"text": transcription.text, "words": transcription.words}
