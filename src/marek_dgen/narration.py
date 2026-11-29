"""Text chunking and WAV assembly for local narration."""

import re
import wave
from pathlib import Path

DEFAULT_CHUNK_LIMIT = 700


def normalize_text(text: str) -> str:
    """Normalize line endings and horizontal whitespace for speech synthesis."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def _split_long(text: str, limit: int) -> list[str]:
    """Deterministically split oversized text on words, then hard characters."""
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > limit:
        cut = remaining.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        part = remaining[:cut].strip()
        if part:
            parts.append(part)
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def chunk_text(text: str, limit: int = DEFAULT_CHUNK_LIMIT) -> list[str]:
    """Split at paragraph, sentence and oversized-text boundaries."""
    if limit < 1:
        raise ValueError("Chunk-size limit must be at least 1 character.")
    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", normalize_text(text)):
        if not paragraph:
            continue
        # Each non-empty line is a section heading or spoken paragraph line.
        for line in paragraph.splitlines():
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
            current = ""
            for sentence in sentences:
                pieces = _split_long(sentence, limit)
                for piece in pieces:
                    if current and len(current) + 1 + len(piece) <= limit:
                        current = f"{current} {piece}"
                    else:
                        if current:
                            chunks.append(current)
                        current = piece
            if current:
                chunks.append(current)
    return chunks


def concatenate_wavs(paths: list[Path], output_path: Path) -> Path:
    """Concatenate uncompressed WAV frames without inserting silence."""
    if not paths:
        raise ValueError("No chunk WAV files to concatenate.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(paths[0]), "rb") as first:
        params = first.getparams()
        # nframes is chunk-specific; every other parameter defines compatibility.
        required_format = params[:3] + params[4:]
        first_frames = first.readframes(first.getnframes())
    with wave.open(str(output_path), "wb") as output:
        output.setparams(params)
        output.writeframes(first_frames)
        for path in paths[1:]:
            with wave.open(str(path), "rb") as chunk:
                chunk_params = chunk.getparams()
                if chunk_params[:3] + chunk_params[4:] != required_format:
                    raise ValueError("Narration chunks have incompatible WAV formats.")
                output.writeframes(chunk.readframes(chunk.getnframes()))
    return output_path
