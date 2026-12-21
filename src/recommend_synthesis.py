#!/usr/bin/env python3
"""Offline synthesis advisor (`recommend_synthesis.py`).

Analysiert die akustische Physik eines Referenz-Samples (nur `numpy` + `scipy`)
und empfiehlt das effizienteste Offline-Verfahren für real-time synthesis engines:
  - `procedural` (Modal / Waveguide)
  - `dwts` (Shared-Dictionary Wavetable)
  - `ddsp` (Harmonic + Filtered Noise)
inkl. Hybrid-Hinweis bei knappem Abstand zwischen Top-2-Kandidaten.

Usage:
    .venv/bin/python tools/recommend_synthesis.py <ref.wav> [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, hilbert, sosfiltfilt


def load_audio_channels(path: Path) -> tuple[np.ndarray, int]:
    """Liest WAV als kanalgetrenntes float64 in ungefähr [-1, 1]."""
    sr, data = wavfile.read(str(path))
    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.dtype == np.uint8:
        audio = (arr.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        audio = arr.astype(np.float64) / float(max(abs(info.min), info.max))
    else:
        audio = arr.astype(np.float64)
    return np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0), int(sr)


def load_mono_audio(path: Path) -> tuple[np.ndarray, int]:
    """Liest WAV und mittelt die Kanäle erst nach dem kanalgetrennten Decode."""
    audio, sr = load_audio_channels(path)
    return np.mean(audio, axis=1), sr


def _estimate_pitch_blocks(mono: np.ndarray, sr: int) -> list[float]:
    """Autokorrelations-F0-Schätzungen für aktive 80-ms-Sustain-Blöcke."""
    block = max(256, int(round(0.080 * sr)))
    if len(mono) < 3 * block or sr <= 0:
        return []
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return []
    start = int(0.10 * len(mono))
    end = int(0.90 * len(mono))
    estimates: list[float] = []
    for pos in range(start, max(start, end - block + 1), block):
        frame = mono[pos : pos + block]
        if len(frame) != block or float(np.sqrt(np.mean(frame * frame))) < peak * 0.025:
            continue
        frame = (frame - np.mean(frame)) * np.hanning(block)
        n_fft = 1 << int(np.ceil(np.log2(2 * block - 1)))
        spec = np.fft.rfft(frame, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:block]
        if ac[0] <= 1e-12:
            continue
        lag_lo = max(1, int(np.ceil(sr / 1500.0)))
        lag_hi = min(block - 1, int(np.floor(sr / 40.0)))
        if lag_hi <= lag_lo:
            continue
        segment = ac[lag_lo : lag_hi + 1] / ac[0]
        lag = lag_lo + int(np.argmax(segment))
        confidence = float(ac[lag] / ac[0])
        if confidence > 0.65:
            estimates.append(float(sr / lag))
    return estimates


def check_sample_quality(sr: int, raw: np.ndarray) -> dict[str, Any]:
    """Prüft Rohkanäle vor Mono-Faltung oder Lautheitsnormalisierung."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0 or sr <= 0:
        raise ValueError("Sample muss ein nichtleeres WAV mit gültiger Samplerate sein")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mono = np.mean(arr, axis=1)
    issues: list[str] = []
    metrics: dict[str, Any] = {}

    clipping_count = int(np.count_nonzero(np.abs(arr) >= 0.995))
    metrics["clipping_samples"] = clipping_count
    if clipping_count > 5:
        issues.append("CLIPPING")

    stereo_corr = 1.0
    if arr.shape[1] >= 2:
        left, right = arr[:, 0], arr[:, 1]
        if np.std(left) > 1e-8 and np.std(right) > 1e-8:
            stereo_corr = float(np.corrcoef(left, right)[0, 1])
        if stereo_corr < 0.85:
            issues.append("REVERB_SUSPECT")
    metrics["stereo_correlation"] = round(stereo_corr, 4)

    win = max(1, int(round(0.050 * sr)))
    frame_count = len(mono) // win
    frame_rms = (
        np.sqrt(np.mean(mono[: frame_count * win].reshape(frame_count, win) ** 2, axis=1))
        if frame_count
        else np.array([], dtype=np.float64)
    )
    peak_rms = float(np.max(frame_rms)) if len(frame_rms) else float(np.sqrt(np.mean(mono * mono)))
    non_silent = frame_rms[frame_rms > max(1e-8, peak_rms * 1e-4)]
    quiet_rms = float(np.min(non_silent)) if len(non_silent) else 0.0
    snr_db = 120.0 if quiet_rms <= 1e-12 else 20.0 * np.log10(max(peak_rms, 1e-12) / quiet_rms)
    metrics["snr_db"] = round(float(snr_db), 2)
    metrics["quietest_50ms_rms"] = round(quiet_rms, 8)
    if snr_db < 45.0:
        issues.append("HIGH_NOISE_FLOOR")

    rumble_ratio = 0.0
    if sr > 80 and len(mono) >= 256:
        n_fft = max(4096, 1 << int(np.ceil(np.log2(len(mono)))))
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        total = float(np.sum(spec))
        if total > 1e-18:
            rumble_ratio = float(np.sum(spec[freqs < 40.0]) / total)
    metrics["sub_40hz_energy_ratio"] = round(rumble_ratio, 6)
    if rumble_ratio > 0.05:
        issues.append("SUB_RUMBLE")

    tail = mono[-min(len(mono), win) :]
    tail_rms = float(np.sqrt(np.mean(tail * tail))) if len(tail) else 0.0
    tail_dbfs = 20.0 * np.log10(max(tail_rms, 1e-12))
    metrics["tail_end_dbfs"] = round(float(tail_dbfs), 2)
    if tail_dbfs > -45.0:
        issues.append("TRUNCATED_TAIL")

    pitches = _estimate_pitch_blocks(mono, sr)
    pitch_std = 0.0
    if len(pitches) >= 3:
        pitch_cents = 1200.0 * np.log2(np.asarray(pitches) / np.median(pitches))
        pitch_std = float(np.std(pitch_cents))
        if pitch_std > 20.0:
            issues.append("PITCH_DRIFT_OR_VIBRATO")
    metrics["pitch_std_cents"] = round(pitch_std, 2)
    metrics["pitch_confident_blocks"] = len(pitches)

    status = "REJECT" if "CLIPPING" in issues or len(issues) >= 3 else "WARN" if issues else "OK"
    return {"status": status, "warnings": issues, "metrics": metrics}


def clean_sample_copy(raw: np.ndarray, sr: int, output_path: Path) -> Path:
    """Schreibt eine neue, hochpassgefilterte und vorne getrimmte WAV-Kopie."""
    audio = np.asarray(raw, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")
    if sr > 80 and len(audio) > 24:
        sos = butter(2, 35.0, btype="highpass", fs=sr, output="sos")
        audio = sosfiltfilt(sos, audio, axis=0) if len(audio) > 64 else audio
    mono = np.mean(audio, axis=1)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    active = np.flatnonzero(np.abs(mono) >= max(1e-6, 0.01 * peak)) if peak > 0.0 else np.array([], dtype=int)
    if len(active):
        start = max(0, int(active[0]) - int(round(0.010 * sr)))
        audio = audio[start:]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = audio.astype(np.float32) if audio.size else np.zeros((1, audio.shape[1]), dtype=np.float32)
    wavfile.write(str(output_path), sr, out[:, 0] if out.shape[1] == 1 else out)
    return output_path


def _trim_active(mono: np.ndarray, sr: int, max_sec: float = 4.0) -> np.ndarray:
    """Schneidet Stille vor dem Onset und lange Totzeit am Ende weg."""
    peak = float(np.max(np.abs(mono)) + 1e-12)
    if peak < 1e-6:
        return mono
    idx = np.flatnonzero(np.abs(mono) >= 0.01 * peak)
    if len(idx) == 0:
        return mono
    start = max(0, int(idx[0]) - int(0.002 * sr))
    end = min(len(mono), int(idx[-1]) + int(0.02 * sr), start + int(max_sec * sr))
    seg = mono[start:end]
    return seg if len(seg) >= 256 else mono


def _stft_mag(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    win = np.hanning(n_fft)
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, n_fft), strides=strides)
    return np.abs(np.fft.rfft(frames * win[None, :], axis=1))


def _spectral_flatness_hi(
    x: np.ndarray,
    sr: int,
    f_min: float = 2000.0,
    global_peak_frame_e: float | None = None,
    active_rel_thresh: float = 5e-3,
) -> float:
    """Mittlere Spectral Flatness >= f_min über energetisch aktive Frames (ohne Raumrauschen im Ausklang)."""
    if len(x) < 128:
        return 0.0
    n_fft = 1024 if len(x) >= 1024 else 256
    hop = max(64, n_fft // 4)
    mag = _stft_mag(x, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    # Hörbares Bogen-/Atemrausch-Band: 2 kHz bis 10 kHz (verhindert Null-Bänder bis Nyquist)
    f_hi = min(10000.0, sr * 0.45)
    mask = (freqs >= f_min) & (freqs <= f_hi)
    if not np.any(mask):
        return 0.0
    power = (mag[:, mask] ** 2) + 1e-18
    frame_e = np.mean(mag ** 2, axis=1)
    ref_e = global_peak_frame_e if global_peak_frame_e is not None else float(np.max(frame_e))
    active = frame_e > (ref_e * active_rel_thresh)
    if not np.any(active):
        return 0.0
    pa = power[active]
    # Nur Frames einbeziehen, die auch >= 2 kHz hörbare Energie tragen (verhindert Floor-Rauschen)
    hi_e = np.mean(pa, axis=1)
    hi_active = hi_e > (ref_e * 1e-4)
    if not np.any(hi_active):
        return 0.0
    pa = pa[hi_active]
    geo = np.exp(np.mean(np.log(pa), axis=1))
    ari = np.mean(pa, axis=1)
    return float(np.clip(np.mean(geo / np.maximum(ari, 1e-18)), 0.0, 1.0))


def _periodicity_autocorr(x: np.ndarray, sr: int, f_min: float = 40.0, f_max: float = 1500.0) -> float:
    """Maximaler normierter Autokorrelations-Peak im Bereich 40–1500 Hz."""
    # Auf repräsentativen aktiven Abschnitt fokussieren (ab 20 ms bis max 1.2 s)
    start = min(len(x) // 4, int(0.02 * sr))
    seg = x[start : min(len(x), start + int(1.2 * sr))]
    if len(seg) < int(0.08 * sr):
        seg = x
    if len(seg) < 64:
        return 0.0
    # Auf <= 16 kHz dezimieren für sauberes/schnelles Pitch-Lag-Fenster
    decim = max(1, int(sr // 16000))
    if decim > 1:
        seg = seg[::decim]
        eff_sr = sr / decim
    else:
        eff_sr = float(sr)
    seg = seg - np.mean(seg)
    energy = float(np.dot(seg, seg))
    if energy < 1e-12:
        return 0.0
    n_fft = 1 << int(np.ceil(np.log2(2 * len(seg))))
    spec = np.fft.rfft(seg, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: len(seg)]
    acf = acf / max(acf[0], 1e-12)
    lag_min = max(1, int(eff_sr / f_max))
    lag_max = min(len(acf) - 1, int(eff_sr / f_min))
    if lag_max <= lag_min:
        return 0.0
    return float(np.clip(np.max(acf[lag_min : lag_max + 1]), 0.0, 1.0))


def extract_features(mono: np.ndarray, sr: int) -> dict[str, float]:
    """Extrahiert alle physikalischen Advisor-Features aus einem Mono-Signal."""
    seg = _trim_active(mono, sr)
    n = len(seg)
    dur_sec = n / float(sr)

    # 1. Geglättete Hilbert-Hüllkurve -> attack_ms (10 % -> 90 % Peak)
    env_raw = np.abs(hilbert(seg))
    # Glättung (~3 ms Tiefpass, nur wenn Signal lang genug für filtfilt)
    cutoff = min(0.45, 160.0 / (0.5 * sr))
    if n > 64 and cutoff > 1e-4:
        sos = butter(2, cutoff, btype="low", output="sos")
        try:
            env = np.maximum(0.0, sosfiltfilt(sos, env_raw))
        except ValueError:
            env = env_raw
    else:
        env = env_raw

    pk_idx = int(np.argmax(env))
    pk_val = float(env[pk_idx]) + 1e-12
    pre = env[: pk_idx + 1]
    i10_arr = np.flatnonzero(pre >= 0.10 * pk_val)
    i90_arr = np.flatnonzero(pre >= 0.90 * pk_val)
    i10 = int(i10_arr[0]) if len(i10_arr) > 0 else 0
    i90 = int(i90_arr[0]) if len(i90_arr) > 0 else pk_idx
    attack_ms = max(0.0, (i90 - i10) * 1000.0 / float(sr))

    # 2. Temporal Centroid (0..1) und Sustain Ratio (Energie 2. Hälfte vs. 1. Hälfte)
    env_sum = float(np.sum(env)) + 1e-12
    t_norm = np.linspace(0.0, 1.0, n)
    temp_centroid = float(np.sum(t_norm * env) / env_sum)

    half = max(1, n // 2)
    e1 = float(np.mean(seg[:half] ** 2)) + 1e-12
    e2 = float(np.mean(seg[half:] ** 2))
    sustain_ratio = float(min(4.0, e2 / e1))

    # 3. Spectral Crest & Spectral Flux IQR (spec_var_iqr) + globale Referenz-Frame-Energie
    n_fft = 1024 if n >= 1024 else 256
    hop = max(64, n_fft // 4)
    mag = _stft_mag(seg, n_fft, hop)
    frame_e = np.mean(mag ** 2, axis=1)
    max_frame_e = float(np.max(frame_e)) if len(frame_e) > 0 else 1e-12
    active = frame_e > (max_frame_e * 5e-3)
    if np.sum(active) >= 2:
        ma = mag[active]
        crests = np.max(ma, axis=1) / (np.mean(ma, axis=1) + 1e-12)
        spectral_crest = float(np.median(crests))
        norms = np.linalg.norm(ma, axis=1, keepdims=True) + 1e-12
        mn = ma / norms
        cos_sim = np.clip(np.sum(mn[1:] * mn[:-1], axis=1), 0.0, 1.0)
        flux = 1.0 - cos_sim
        q75, q25 = np.percentile(flux, [75, 25])
        spec_var_iqr = float(q75 - q25)
    else:
        spectral_crest = 1.0
        spec_var_iqr = 0.0

    # 4. Spectral Flatness >= 2 kHz getrennt nach Attack (erste 60 ms) und Sustain
    atk_n = min(n, int(0.060 * sr))
    sfm_attack_hi = _spectral_flatness_hi(
        seg[:atk_n], sr, 2000.0, global_peak_frame_e=max_frame_e, active_rel_thresh=1e-3
    )
    if n > atk_n + 256:
        sfm_sustain_hi = _spectral_flatness_hi(
            seg[atk_n:], sr, 2000.0, global_peak_frame_e=max_frame_e, active_rel_thresh=5e-3
        )
    else:
        sfm_sustain_hi = sfm_attack_hi

    # 5. Periodizität (Autokorrelations-Peak 40–1500 Hz)
    periodicity = _periodicity_autocorr(seg, sr, 40.0, 1500.0)

    return {
        "duration_sec": round(dur_sec, 4),
        "sample_rate": float(sr),
        "attack_ms": round(attack_ms, 3),
        "temp_centroid": round(temp_centroid, 4),
        "sustain_ratio": round(sustain_ratio, 4),
        "sfm_attack_hi": round(sfm_attack_hi, 4),
        "sfm_sustain_hi": round(sfm_sustain_hi, 4),
        "spectral_crest": round(spectral_crest, 3),
        "spec_var_iqr": round(spec_var_iqr, 5),
        "periodicity": round(periodicity, 4),
    }


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def recommend_method(features: dict[str, float]) -> dict[str, Any]:
    """Gewichtetes Scoring für Procedural (Modal/Waveguide) vs. DWTS vs. DDSP."""
    attack_ms = features["attack_ms"]
    temp_c = features["temp_centroid"]
    sustain_r = features["sustain_ratio"]
    sfm_atk = features["sfm_attack_hi"]
    sfm_sus = features["sfm_sustain_hi"]
    crest = features["spectral_crest"]
    spec_iqr = features["spec_var_iqr"]
    period = features["periodicity"]

    # Abgeleitete physikalische Indikatoren (0..1)
    # Abklingendes Profil dominiert bei kurzem Sustain-Ratio (< 0.25) und frühem Temp.-Centroid (< 0.35)
    decaying = _clamp01((0.35 - sustain_r) / 0.30) * 0.60 + _clamp01((0.38 - temp_c) / 0.20) * 0.40
    impulsive = _clamp01(0.65 * decaying + 0.35 * (1.0 - _clamp01(attack_ms / 45.0)))
    sustained = _clamp01(_clamp01(sustain_r / 0.45) * 0.60 + _clamp01((temp_c - 0.24) / 0.24) * 0.40)
    noise_attack_only = _clamp01((sfm_atk - sfm_sus) / 0.15)
    noise_sustained = _clamp01(sfm_sus / 0.16)
    spectral_motion = _clamp01(spec_iqr / 0.015)
    low_period = _clamp01((0.80 - period) / 0.55)
    high_period = _clamp01((period - 0.60) / 0.35)
    low_crest = _clamp01((14.0 - crest) / 11.0)

    # 1. Prozedural (Modal / Waveguide): impulsiv/abklingend, niedrigere Periodizität oder Rauschen nur im Attack
    score_procedural = (
        0.58 * impulsive
        + 0.16 * low_period
        + 0.14 * noise_attack_only
        + 0.12 * (1.0 - sustained)
    )

    # 2. DWTS: getragen + hohe Periodizität + wenig Dauerrauschen (skaliert mit Sustain-Anteil)
    score_dwts = sustained * (
        0.45 * high_period
        + 0.35 * (1.0 - noise_sustained)
        + 0.20 * (1.0 - spectral_motion * 0.6)
    )

    # 3. DDSP: getragen + anhaltendes Hochtonrauschen (Bogen/Atem) + starke Spektralbewegung
    score_ddsp = (0.35 + 0.65 * sustained) * (
        0.46 * noise_sustained
        + 0.42 * spectral_motion
        + 0.12 * low_crest
    )

    raw_scores = {
        "procedural": score_procedural,
        "dwts": score_dwts,
        "ddsp": score_ddsp,
    }
    total = sum(raw_scores.values()) + 1e-12
    norm_scores = {k: round(v / total, 4) for k, v in raw_scores.items()}
    ranked = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
    best_id, best_val = ranked[0]
    second_id, second_val = ranked[1]
    margin = (best_val - second_val) / max(best_val, 1e-9)

    labels = {
        "procedural": "Prozedural (Modal/Waveguide)",
        "dwts": "DWTS (Shared-Dictionary Wavetable)",
        "ddsp": "DDSP (Harmonic + Filtered Noise)",
    }

    hybrid_hint = None
    if margin < 0.18:
        hybrid_hint = (
            f"Knapper Abstand ({margin * 100:.1f}%): Hybrid erwägen — "
            f"{labels[best_id]} + {labels[second_id]}"
        )

    reasons: list[str] = []
    if best_id == "procedural":
        if attack_ms < 25.0:
            reasons.append(f"sehr kurzer Attack ({attack_ms:.1f} ms)")
        if temp_c < 0.35:
            reasons.append(f"abklingendes Profil (temp_centroid={temp_c:.2f})")
        if period < 0.72:
            reasons.append(f"reduzierte/inharmonische Periodizität ({period:.2f})")
        if sfm_atk > sfm_sus + 0.05:
            reasons.append(f"Rauschen konzentriert im Attack ({sfm_atk:.2f} vs. {sfm_sus:.2f})")
    elif best_id == "dwts":
        reasons.append(f"hohe Periodizität ({period:.2f})")
        reasons.append(f"getragenes Sustain (sustain_ratio={sustain_r:.2f}, temp_centroid={temp_c:.2f})")
        reasons.append(f"geringes Dauerrauschen (sfm_sustain_hi={sfm_sus:.3f})")
    else:
        reasons.append(f"anhaltendes Hochtonrauschen (sfm_sustain_hi={sfm_sus:.3f})")
        reasons.append(f"starke Spektralbewegung (spec_var_iqr={spec_iqr:.4f})")
        if sustained > 0.45:
            reasons.append(f"getragenes Profil (sustain_ratio={sustain_r:.2f})")

    return {
        "recommended_id": best_id,
        "recommended_label": labels[best_id],
        "runner_up_id": second_id,
        "confidence_margin": round(margin, 4),
        "hybrid_hint": hybrid_hint,
        "scores_raw": {k: round(v, 4) for k, v in raw_scores.items()},
        "scores_normalized": norm_scores,
        "rationale": reasons,
    }


def analyze_file(path: Path, clean_out: Path | None = None) -> dict[str, Any]:
    raw, sr = load_audio_channels(path)
    quality = check_sample_quality(sr, raw)
    analysis_raw = raw
    if clean_out is not None:
        clean_sample_copy(raw, sr, clean_out)
        analysis_raw, _ = load_audio_channels(clean_out)
        quality["cleaned_copy"] = str(clean_out)
    mono = np.mean(analysis_raw, axis=1)
    features = extract_features(mono, sr)
    decision = recommend_method(features)
    ranking = [
        {
            "id": method_id,
            "score": decision["scores_raw"][method_id],
            "score_normalized": decision["scores_normalized"][method_id],
        }
        for method_id in sorted(decision["scores_raw"], key=decision["scores_raw"].get, reverse=True)
    ]
    return {
        "file": str(path),
        "sample_quality": quality,
        "features": features,
        "recommendation": decision,
        "ranking": ranking,
        "hybrid_hint": decision["hybrid_hint"],
        "reasons": decision["rationale"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline synthesis advisor: empfiehlt Prozedural (Modal/Waveguide), DWTS oder DDSP.",
    )
    parser.add_argument("ref_wav", type=Path, help="Pfad zur Referenz-WAV-Datei")
    parser.add_argument("--clean-out", type=Path, help="Schreibt eine neue, sanft bereinigte WAV-Kopie (Original bleibt unverändert)")
    parser.add_argument("--json", action="store_true", help="Ausgabe als kompaktes JSON")
    args = parser.parse_args(argv)

    if not args.ref_wav.is_file():
        print(f"ERR: Datei nicht gefunden: {args.ref_wav}", file=sys.stderr)
        return 2

    try:
        res = analyze_file(args.ref_wav, args.clean_out)
    except (OSError, ValueError, FileExistsError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    f = res["features"]
    r = res["recommendation"]
    q = res["sample_quality"]
    print(f"Datei: {res['file']}")
    print(f"Sample-QA: {q['status']} | Warnungen: {', '.join(q['warnings']) or 'keine'}")
    print(
        f"QA-Werte: SNR={q['metrics']['snr_db']:.1f}dB | "
        f"Tail={q['metrics']['tail_end_dbfs']:.1f}dBFS | "
        f"Pitch-Std={q['metrics']['pitch_std_cents']:.1f}cent | "
        f"Clips={q['metrics']['clipping_samples']}"
    )
    if q.get("cleaned_copy"):
        print(f"Bereinigte Kopie: {q['cleaned_copy']}")
    print(f"Empfehlung: {r['recommended_label']} (Vorsprung: {r['confidence_margin']*100:.1f}%)")
    if r["hybrid_hint"]:
        print(f"Hinweis: {r['hybrid_hint']}")
    print(
        f"Scores: procedural={r['scores_raw']['procedural']:.3f} | "
        f"dwts={r['scores_raw']['dwts']:.3f} | ddsp={r['scores_raw']['ddsp']:.3f}"
    )
    print(
        f"Features: attack={f['attack_ms']:.1f}ms | temp_c={f['temp_centroid']:.3f} | "
        f"sustain_r={f['sustain_ratio']:.3f} | sfm_atk={f['sfm_attack_hi']:.3f} | "
        f"sfm_sus={f['sfm_sustain_hi']:.3f} | crest={f['spectral_crest']:.1f} | "
        f"spec_iqr={f['spec_var_iqr']:.5f} | period={f['periodicity']:.3f}"
    )
    if r["rationale"]:
        print("Gründe: " + "; ".join(r["rationale"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
