"""Standalone CLI for narrating plain-text lessons with local Coqui XTTS."""

import json
from pathlib import Path

import click

from marek_dgen.narration import DEFAULT_CHUNK_LIMIT, chunk_text, concatenate_wavs
from marek_dgen.tts import synthesize_segment

XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
MANIFEST_NAME = "narration_manifest.json"


def initialize_tts(model_name: str, device: str):
    """Initialize XTTS using its trusted checkpoint on PyTorch 2.6+."""
    import torch
    from TTS.api import TTS

    original_torch_load = torch.load

    def load_trusted_checkpoint(*args, **kwargs):
        # Only use this for the trusted Coqui checkpoint: pickle deserialization
        # can execute arbitrary code when weights_only is disabled.
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    torch.load = load_trusted_checkpoint
    try:
        return TTS(model_name).to(device)
    finally:
        torch.load = original_torch_load


def resolve_device(requested: str) -> str:
    """Resolve auto without initializing a model or triggering a download."""
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


@click.command()
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--speaker-wav",
    required=True,
    type=click.Path(path_type=Path),
    help="Authorized speaker reference WAV file.",
)
@click.option("--language", default="en", show_default=True)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "cpu"]),
    default="auto",
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default="output/narration",
    show_default=True,
)
@click.option(
    "--chunk-size",
    type=click.IntRange(min=1),
    default=DEFAULT_CHUNK_LIMIT,
    show_default=True,
    help="Conservative maximum characters per synthesis chunk.",
)
def main(source, speaker_wav, language, device, output_dir, chunk_size):
    """Narrate an English or Czech UTF-8 plain-text SOURCE into one WAV."""
    if not speaker_wav.is_file():
        raise click.ClickException(f"Speaker WAV does not exist: {speaker_wav}")

    try:
        text = source.read_text(encoding="utf-8")
        chunks = chunk_text(text, limit=chunk_size)
    except (OSError, UnicodeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if not chunks:
        raise click.ClickException("Input contains no text to narrate.")

    selected_device = resolve_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_wav = output_dir / "lesson.wav"
    manifest_path = output_dir / MANIFEST_NAME
    manifest = {
        "model": XTTS_MODEL,
        "language": language,
        "device": selected_device,
        "source": str(source),
        "speaker_wav": str(speaker_wav),
        "chunk_size": chunk_size,
        "chunks": [],
        "chunk_wavs": [],
        "output_wav": str(final_wav),
        "skipped_chunks": [],
        "failed_chunks": [],
    }

    click.echo(f"Initializing {XTTS_MODEL} on {selected_device}...")
    try:
        tts_model = initialize_tts(XTTS_MODEL, selected_device)
    except Exception as exc:
        manifest["failed_chunks"].append(
            {"index": None, "text": None, "error": f"Model initialization: {exc}"}
        )
        write_manifest(manifest_path, manifest)
        raise click.ClickException(f"Unable to initialize TTS: {exc}") from exc

    click.echo(f"Narrating {len(chunks)} chunks...")
    paths = []
    for index, chunk in enumerate(chunks, start=1):
        filename = f"chunk_{index:04d}.wav"
        path = output_dir / filename
        try:
            synthesize_segment(
                tts_model=tts_model,
                text=chunk,
                speaker_wav=str(speaker_wav),
                output_path=str(path),
                language=language,
            )
        except Exception as exc:
            click.echo(f"Synthesis failed for chunk {index}.", err=True)
            manifest["failed_chunks"].append(
                {"index": index, "text": chunk, "error": str(exc)}
            )
            write_manifest(manifest_path, manifest)
            raise click.ClickException(
                f"Narration failed at chunk {index}; see {manifest_path}. "
                "No incomplete lesson WAV was assembled."
            ) from exc
        manifest["chunks"].append({"index": index, "text": chunk})
        manifest["chunk_wavs"].append(filename)
        paths.append(path)
        write_manifest(manifest_path, manifest)
        click.echo(f"[{index}/{len(chunks)}] {filename}")

    try:
        concatenate_wavs(paths, final_wav)
    except Exception as exc:
        manifest["failed_chunks"].append(
            {"index": None, "text": None, "error": f"WAV assembly: {exc}"}
        )
        write_manifest(manifest_path, manifest)
        raise click.ClickException(f"Unable to assemble narration: {exc}") from exc
    write_manifest(manifest_path, manifest)
    click.echo(f"Narrated lesson: {final_wav}")
    click.echo(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
