import json
from pathlib import Path

from pydantic import BaseModel, Field


class TranscriptionConfig(BaseModel):
    device: str | None = None
    batch_size: int | None = None
    compute_type: str | None = None
    speakers_count: int | None = 2
    # ASR model: whisperx built-in name (e.g. "large-v2", "large-v3-turbo")
    # or a Hugging Face fine-tune id (e.g. "mikr/whisper-medium-czech-cv11").
    # Note: HF checkpoints are auto-converted to CTranslate2 format on first load.
    model_name: str | None = None
    # Force transcription language (e.g. "cs" for Czech); None = auto-detect.
    language: str | None = None
    # Pyannote diarization pipeline id; None = whisperx default (3.1).
    # Newer option: "pyannote/speaker-diarization-community-1" (gated, needs HF token).
    diarization_model: str | None = None


class TranslationConfig(BaseModel):
    default_model: str = "qwen3.5"
    default_temperature: float = 0.05
    default_max_tokens: int = 75


class TTSConfig(BaseModel):
    voices_mapping: dict[str, str]
    language: str = "cs"
    output_format: str = "wav"


class OutputConfig(BaseModel):
    directory: str = "output"
    naming_pattern: str = "{speaker}_{index}.wav"


class AssemblyConfig(BaseModel):
    video_suffix: str = "_CZ"
    output_format: str = "mp4"


class SubtitlesConfig(BaseModel):
    """Settings for burned-in ASS subtitles."""

    enabled: bool = False
    bilingual: bool = False
    font_name: str = "Arial"
    font_size: int = 20
    secondary_font_size: int = 14
    # ASS color format: &HAABBGGRR
    primary_color: str = "&H00FFFFFF"      # white (translated)
    secondary_color: str = "&H00C0C0C0"    # light gray (original)
    outline_color: str = "&H00000000"      # black
    margin_v: int = 30
    include_skipped: bool = True           # show text for segments without dubbed audio


class AppConfig(BaseModel):
    content_description: str = ""
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    tts: TTSConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    assembly: AssemblyConfig = Field(default_factory=AssemblyConfig)
    subtitles: SubtitlesConfig = Field(default_factory=SubtitlesConfig)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate the advanced configuration JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return AppConfig(**data)
