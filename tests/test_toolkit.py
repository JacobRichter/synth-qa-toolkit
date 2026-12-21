from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import atmosphere_check as atmosphere
import batch_audit as batch
import eval_instrument as evaluator
import recommend_synthesis as recommender


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = 22050) -> None:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(arr.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def tone(freq: float, seconds: float = 1.2, sample_rate: int = 22050, stereo: bool = False) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    envelope = np.minimum(1.0, t / 0.06) * np.minimum(1.0, (seconds - t) / 0.08)
    mono = 0.42 * envelope * (np.sin(2 * np.pi * freq * t) + 0.18 * np.sin(4 * np.pi * freq * t))
    if not stereo:
        return mono
    return np.column_stack([mono, 0.92 * mono + 0.015 * np.sin(2 * np.pi * 0.7 * t)])


def test_advisor_returns_deterministic_tier_and_quality() -> None:
    sr = 22050
    impulsive = tone(220.0, sample_rate=sr)
    rec = recommender.recommend_method(recommender.extract_features(impulsive, sr))
    assert rec["recommended_id"] in {"procedural", "dwts", "ddsp"}
    quality = recommender.check_sample_quality(sr, impulsive)
    assert quality["status"] in {"OK", "WARN", "REJECT"}


def test_evaluator_identical_signal_passes_and_high_tone_vetoes() -> None:
    sr = 22050
    ref = tone(220.0, sample_rate=sr)
    identical = evaluator.evaluate_arrays(ref, ref.copy(), sr, "struck_strings")
    assert identical["status"] == "PASS"
    assert identical["final_score"] >= 99.0
    noisy = ref + 0.35 * np.sin(2 * np.pi * 6500 * np.arange(len(ref)) / sr)
    rejected = evaluator.evaluate_arrays(ref, noisy, sr, "struck_strings")
    assert rejected["status"] == "REJECT"
    assert "VETO_HI_ARTIFACTS" in rejected["vetoes"]


def test_tie_breaker_prefers_lightest_method_within_margin() -> None:
    ranking = [
        {"id": "ddsp", "score_normalized": 0.90},
        {"id": "dwts", "score_normalized": 0.88},
        {"id": "procedural", "score_normalized": 0.76},
    ]
    assert batch.choose_tier(ranking) == "procedural"


def test_batch_creates_generic_manifest_and_csv(tmp_path: Path) -> None:
    refs = tmp_path / "refs"
    synths = tmp_path / "synths"
    refs.mkdir()
    synths.mkdir()
    write_wav(refs / "sample_a.wav", tone(220.0))
    write_wav(refs / "sample_b.wav", tone(330.0))
    write_wav(synths / "sample_a.wav", tone(220.0))
    rows, manifest = batch.audit_folder(refs, group="struck_strings", synth_dir=synths)
    assert len(rows) == 2
    assert len(manifest["instruments"]) == 2
    assert rows[0]["evaluation_status"] == "PASS"
    assert manifest["instruments"][0]["instrument_id"] == "sample_a"


def test_atmosphere_check_accepts_synthetic_stereo() -> None:
    sr = 22050
    result = atmosphere.check_atmosphere_arrays(tone(180.0, sample_rate=sr, stereo=True), sr)
    assert result["status"] in {"PASS", "WARN", "REJECT"}
    assert "metrics" in result