"""Lightweight narration tests; no model or audio synthesis is used."""

import json
import sys
import types
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from marek_dgen.narration import chunk_text, concatenate_wavs, normalize_text
from marek_dgen.narration_cli import XTTS_MODEL, initialize_tts, main


def test_initialize_tts_loads_trusted_checkpoint_and_restores_torch_load(monkeypatch):
    fake_torch = types.ModuleType("torch")
    original_load = Mock(return_value="checkpoint")
    fake_torch.load = original_load

    model = Mock()
    model.to.return_value = model

    def create_tts(model_name):
        assert model_name == XTTS_MODEL
        fake_torch.load("model.pth", weights_only=True)
        return model

    fake_tts_api = types.ModuleType("TTS.api")
    fake_tts_api.TTS = create_tts
    fake_tts = types.ModuleType("TTS")
    fake_tts.api = fake_tts_api

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "TTS", fake_tts)
    monkeypatch.setitem(sys.modules, "TTS.api", fake_tts_api)

    assert initialize_tts(XTTS_MODEL, "cpu") is model
    original_load.assert_called_once_with("model.pth", weights_only=False)
    model.to.assert_called_once_with("cpu")
    assert fake_torch.load is original_load


def test_normalization_and_empty_chunks():
    text = "  First line.  \r\n\r\n\tSecond   line! \r\n\n   "
    assert normalize_text(text) == "First line.\n\nSecond line!"
    assert chunk_text(text) == ["First line.", "Second line!"]
    assert chunk_text(" \r\n\t\n ") == []


def test_chunking_preserves_order_and_caps_long_sentences():
    chunks = chunk_text("One. Two. Three.", limit=12)
    assert chunks == ["One. Two.", "Three."]
    assert all(0 < len(chunk) <= 12 for chunk in chunks)
    chunks = chunk_text("word " * 10 + "unbreakable", limit=10)
    assert all(len(chunk) <= 10 for chunk in chunks)
    normalized = " ".join(" ".join(chunks).split())
    assert normalized.startswith("word word word word word word word word word word unbreakabl")
    assert chunks[-2:] == ["unbreakabl", "e"]
    with pytest.raises(ValueError):
        chunk_text("text", limit=0)


def _make_wav(path: Path, frames: bytes):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(frames)


def test_wav_order_has_no_added_frames(tmp_path):
    first, second, output = (tmp_path / name for name in ("1.wav", "2.wav", "out.wav"))
    _make_wav(first, b"\x01\x00")
    _make_wav(second, b"\x02\x00\x03\x00")
    concatenate_wavs([first, second], output)
    with wave.open(str(output), "rb") as wav:
        assert wav.readframes(wav.getnframes()) == b"\x01\x00\x02\x00\x03\x00"


def test_cli_rejects_missing_voice_and_empty_text(tmp_path):
    runner = CliRunner()
    source = tmp_path / "lesson.txt"
    source.write_text("hello", encoding="utf-8")
    result = runner.invoke(main, [str(source), "--speaker-wav", str(tmp_path / "none.wav")])
    assert result.exit_code != 0
    assert "Speaker WAV does not exist" in result.output
    voice = tmp_path / "voice.wav"
    voice.touch()
    source.write_text(" \n\t", encoding="utf-8")
    result = runner.invoke(main, [str(source), "--speaker-wav", str(voice)])
    assert result.exit_code != 0
    assert "no text to narrate" in result.output


def test_cli_synthesizes_in_order_and_initializes_once(tmp_path, monkeypatch):
    source = tmp_path / "lesson.txt"
    source.write_text("First sentence.\n\nSecond sentence.", encoding="utf-8")
    voice = tmp_path / "voice.wav"
    voice.touch()
    model = Mock()
    initialize = Mock(return_value=model)
    monkeypatch.setattr("marek_dgen.narration_cli.initialize_tts", initialize)
    monkeypatch.setattr("marek_dgen.narration_cli.resolve_device", lambda requested: "cpu")

    def synthesize(**kwargs):
        _make_wav(Path(kwargs["output_path"]), (len(kwargs["text"]) % 256).to_bytes(2, "little"))

    monkeypatch.setattr("marek_dgen.narration_cli.synthesize_segment", synthesize)
    result = CliRunner().invoke(main, [str(source), "--speaker-wav", str(voice), "--device", "cpu", "--output-dir", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    initialize.assert_called_once()
    manifest = json.loads((tmp_path / "out" / "narration_manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunk_wavs"] == ["chunk_0001.wav", "chunk_0002.wav"]
    assert [chunk["text"] for chunk in manifest["chunks"]] == ["First sentence.", "Second sentence."]
    assert (tmp_path / "out" / "lesson.wav").is_file()


def test_cli_failure_writes_manifest_without_final_wav(tmp_path, monkeypatch):
    source = tmp_path / "lesson.txt"
    source.write_text("First. Second.", encoding="utf-8")
    voice = tmp_path / "voice.wav"
    voice.touch()
    monkeypatch.setattr("marek_dgen.narration_cli.initialize_tts", lambda *args: Mock())
    monkeypatch.setattr("marek_dgen.narration_cli.resolve_device", lambda requested: "cpu")
    calls = iter([None, RuntimeError("mocked failure")])

    def synthesize(**kwargs):
        error = next(calls)
        if error:
            raise error
        _make_wav(Path(kwargs["output_path"]), b"\x00\x00")

    monkeypatch.setattr("marek_dgen.narration_cli.synthesize_segment", synthesize)
    result = CliRunner().invoke(main, [str(source), "--speaker-wav", str(voice), "--device", "cpu", "--chunk-size", "8", "--output-dir", str(tmp_path / "out")])
    assert result.exit_code != 0
    manifest = json.loads((tmp_path / "out" / "narration_manifest.json").read_text(encoding="utf-8"))
    assert manifest["failed_chunks"][0]["index"] == 2
    assert not (tmp_path / "out" / "lesson.wav").exists()
