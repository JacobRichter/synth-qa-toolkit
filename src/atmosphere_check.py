#!/usr/bin/env python3
"""Offline ambience analysis (`atmosphere_check.py`).

Prüft nicht-intrusive Raumatmosphären (3–5 Min. oder kürzere Stichproben) ohne
Referenz-WAV gegen harte Aufmerksamkeits- & Umhüllungs-Zielkorridore (nur `numpy` + `scipy`):
  1. Sprachband-Freihaltung (`600 Hz – 3 kHz`): Energieanteil im Zielkorridor
  2. Geringer Spectral Flux & fehlende Onset-Spikes (hartes Veto bei Aufmerksamkeits-Transienten)
  3. Nicht-Periodizität (Autokorrelations-Check gegen ungewollte Loops/Beats)
  4. Räumliche Dekorrelation (IACC-Proxy / Stereo-Korrelation über die 4×4-FDN)

Usage:
    .venv/bin/python tools/atmosphere_check.py <atmosphere.wav> [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

DEFAULT_CORRIDOR: dict[str, float] = {
    "speech_band_max_ratio": 0.42,      # Max. Energieanteil in 600 Hz – 3 kHz
    "flux_median_max": 0.08,            # Ruhige Textur
    "onset_spike_ratio_max": 6.5,       # Max. Ratio (Peak-Flux / Median-Flux) -> Veto bei Transienten-Spikes
    "onset_spike_abs_max": 0.25,        # Absolutes Spike-Limit für normierten Flux (1 - cos_sim)
    "periodicity_max": 0.35,            # Max. Beat-/Loop-Autokorrelation (0.25–4.0 s)
    "iacc_abs_max": 0.65,               # Max. |IACC| bzw. Stereo-Korrelation (<= 0.65 = umhüllend)
}


def load_stereo_wav(path: Path) -> tuple[np.ndarray, int, bool]:
    """Liest PCM/Float-WAV als (N, 2) float64 und meldet, ob die Quelle echtes Stereo war."""
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n = wf.getnframes()
            raw = wf.readframes(n)
        if sw == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif sw == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            ints = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            ints = np.where(ints >= (1 << 23), ints - (1 << 24), ints)
            data = ints.astype(np.float64) / float(1 << 23)
        elif sw == 4:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / float(1 << 31)
        else:
            raise ValueError(f"Unsupported sample width: {sw}")
        arr = data.reshape(-1, ch)
    except wave.Error:
        sr, raw_arr = wavfile.read(str(path))
        arr = np.asarray(raw_arr, dtype=np.float64)
        if np.issubdtype(raw_arr.dtype, np.integer):
            info = np.iinfo(raw_arr.dtype)
            arr = arr / max(abs(info.min), info.max)
        if arr.ndim == 1:
            arr = arr[:, None]

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    is_stereo = arr.shape[1] >= 2
    if not is_stereo:
        stereo = np.repeat(arr[:, :1], 2, axis=1)
    else:
        stereo = arr[:, :2]
    return stereo, int(sr), is_stereo


def _stft_mag(x: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    win = np.hanning(n_fft)
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, n_fft), strides=strides)
    return np.abs(np.fft.rfft(frames * win[None, :], axis=1))


def _estimate_iacc(left: np.ndarray, right: np.ndarray, sr: int) -> tuple[float, float]:
    """Berechnet Stereo-Zero-Lag-Korrelation und IACC (Max |r(tau)| für |tau| <= 1 ms)."""
    l = left - np.mean(left)
    r = right - np.mean(right)
    norm = float(np.sqrt(np.dot(l, l) * np.dot(r, r))) + 1e-12
    zero_lag_corr = float(np.clip(np.dot(l, r) / norm, -1.0, 1.0))

    max_lag = max(1, int(round(0.001 * sr)))  # ±1 ms interaurale Laufzeit
    # Auf repräsentativen Block <= 30 s begrenzen für schnelle FFT-Kreuzkorrelation
    cap = min(len(l), int(30.0 * sr))
    ls, rs = l[:cap], r[:cap]
    n_fft = 1 << int(np.ceil(np.log2(len(ls) + 2 * max_lag)))
    xcorr = np.fft.irfft(np.fft.rfft(ls, n=n_fft) * np.conj(np.fft.rfft(rs, n=n_fft)), n=n_fft)
    n_s = float(np.sqrt(np.dot(ls, ls) * np.dot(rs, rs))) + 1e-12
    lags = np.concatenate([xcorr[-max_lag:], xcorr[: max_lag + 1]]) / n_s
    iacc = float(np.clip(np.max(np.abs(lags)), 0.0, 1.0))
    return zero_lag_corr, iacc


def _envelope_periodicity(mono: np.ndarray, sr: int, min_lag_sec: float = 0.25, max_lag_sec: float = 4.0) -> float:
    """Autokorrelations-Peak der 100-Hz-Energiehüllkurve gegen ungewollte Beats/Loops."""
    hop = max(1, int(sr // 100))  # ~100 Hz Hüllkurvenrate
    n_f = len(mono) // hop
    if n_f < 60:
        return 0.0
    env = np.sqrt(np.mean(mono[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
    env_mean = float(np.mean(env))
    env_std = float(np.std(env))
    # Sehr ruhige, nahezu konstante Drones (< 6 % Modulationstiefe) nicht als Beat-Loop fehlalarmieren
    if env_mean < 1e-9 or (env_std / env_mean) < 0.06:
        return 0.0
    env = env - env_mean
    energy = float(np.dot(env, env))
    if energy < 1e-12:
        return 0.0
    n_fft = 1 << int(np.ceil(np.log2(2 * len(env))))
    spec = np.fft.rfft(env, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: len(env)]
    acf = acf / max(acf[0], 1e-12)
    eff_rate = sr / float(hop)
    lo = max(1, int(round(min_lag_sec * eff_rate)))
    hi = min(len(acf) - 1, int(round(max_lag_sec * eff_rate)))
    if hi <= lo:
        return 0.0
    return float(np.clip(np.max(acf[lo : hi + 1]), 0.0, 1.0))


def check_atmosphere_arrays(
    stereo: np.ndarray,
    sr: int,
    *,
    is_stereo: bool = True,
    corridor: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Prüft ein Stereo-Atmosphärensignal gegen den psychoakustischen Ruhe-Korridor."""
    lim = {**DEFAULT_CORRIDOR, **(corridor or {})}
    if stereo.ndim != 2 or stereo.shape[1] < 2:
        raise ValueError("Erwarte (N, 2) Stereo-Array")
    left = stereo[:, 0].astype(np.float64)
    right = stereo[:, 1].astype(np.float64)
    mono = 0.5 * (left + right)
    dur_sec = len(mono) / float(sr)

    # 1. Sprachband-Freihaltung (600 Hz – 3 kHz)
    mag = _stft_mag(mono, 2048, 512)
    freqs = np.fft.rfftfreq(2048, 1.0 / sr)
    psd = np.mean(mag ** 2, axis=0)
    tot_e = float(np.sum(psd)) + 1e-18
    speech_mask = (freqs >= 600.0) & (freqs <= 3000.0)
    low_mask = freqs < 600.0
    high_mask = freqs > 3000.0
    speech_band_ratio = float(np.sum(psd[speech_mask]) / tot_e)
    low_band_ratio = float(np.sum(psd[low_mask]) / tot_e)
    high_band_ratio = float(np.sum(psd[high_mask]) / tot_e)

    # 2. Spectral Flux & Onset-Spikes
    frame_e = np.mean(mag ** 2, axis=1)
    active = frame_e > (float(np.max(frame_e)) * 1e-4)
    if np.sum(active) >= 4:
        ma = mag[active]
        norms = np.linalg.norm(ma, axis=1, keepdims=True) + 1e-12
        mn = ma / norms
        cos_sim = np.clip(np.sum(mn[1:] * mn[:-1], axis=1), 0.0, 1.0)
        flux = 1.0 - cos_sim
        flux_median = float(np.median(flux))
        flux_p99 = float(np.percentile(flux, 99))
        flux_max = float(np.max(flux))
        spike_ratio = flux_p99 / max(flux_median, 1e-4)
        # Kurzzeit-RMS-Spike-Check (50 ms Fenster vs Median)
        w = max(64, int(0.050 * sr))
        nw = len(mono) // w
        if nw >= 4:
            rms_w = np.sqrt(np.mean(mono[: nw * w].reshape(nw, w) ** 2, axis=1))
            rms_med = float(np.median(rms_w)) + 1e-9
            rms_crest_db = float(20.0 * np.log10(float(np.max(rms_w)) / rms_med))
        else:
            rms_crest_db = 0.0
    else:
        flux_median = 0.0
        flux_p99 = 0.0
        flux_max = 0.0
        spike_ratio = 1.0
        rms_crest_db = 0.0

    # 3. Nicht-Periodizität (Beats / ungewollte Loops 0.25–4.0 s)
    periodicity = _envelope_periodicity(mono, sr, 0.25, 4.0)

    # 4. Räumliche Dekorrelation (IACC / Stereo-Korrelation)
    if is_stereo:
        stereo_corr, iacc = _estimate_iacc(left, right, sr)
    else:
        stereo_corr, iacc = 1.0, 1.0

    # Veto-Gates
    vetoes: list[str] = []
    if speech_band_ratio > lim["speech_band_max_ratio"]:
        vetoes.append("VETO_SPEECH_BAND_MASKING")
    if flux_median > lim["flux_median_max"] or (
        flux_p99 > lim["onset_spike_abs_max"] and spike_ratio > lim["onset_spike_ratio_max"]
    ):
        vetoes.append("VETO_ATTENTION_TRANSIENT")
    if periodicity > lim["periodicity_max"]:
        vetoes.append("VETO_LOOP_PERIODICITY")
    if is_stereo and iacc > lim["iacc_abs_max"]:
        vetoes.append("VETO_NARROW_STEREO_IMAGE")

    # Ruhe-/Umhüllungs-Score (0..100, nur wenn kein Veto)
    s_speech = float(np.clip(1.0 - max(0.0, speech_band_ratio - 0.12) / 0.50, 0.0, 1.0))
    s_flux = float(np.clip(np.exp(-6.0 * flux_median), 0.0, 1.0))
    s_period = float(np.clip(1.0 - periodicity / 0.65, 0.0, 1.0))
    s_space = float(np.clip(1.0 - iacc, 0.0, 1.0)) if is_stereo else 0.5
    raw_score = (0.30 * s_speech + 0.30 * s_flux + 0.20 * s_period + 0.20 * s_space) * 100.0
    status = "REJECT" if vetoes else "PASS"
    final_score = 0.0 if vetoes else round(raw_score, 2)

    return {
        "status": status,
        "final_score": final_score,
        "raw_score": round(raw_score, 2),
        "vetoes": vetoes,
        "duration_sec": round(dur_sec, 2),
        "sample_rate": sr,
        "is_stereo": is_stereo,
        "metrics": {
            "low_band_ratio": round(low_band_ratio, 4),
            "speech_band_ratio_600_3000hz": round(speech_band_ratio, 4),
            "high_band_ratio": round(high_band_ratio, 4),
            "flux_median": round(flux_median, 5),
            "flux_p99": round(flux_p99, 5),
            "flux_max": round(flux_max, 5),
            "onset_spike_ratio": round(spike_ratio, 3),
            "rms_crest_db": round(rms_crest_db, 2),
            "env_periodicity_0_25_4s": round(periodicity, 4),
            "stereo_corr_zero_lag": round(stereo_corr, 4),
            "iacc_1ms": round(iacc, 4),
        },
        "corridor": lim,
    }


def check_atmosphere_file(path: Path) -> dict[str, Any]:
    stereo, sr, is_stereo = load_stereo_wav(path)
    res = check_atmosphere_arrays(stereo, sr, is_stereo=is_stereo)
    res["file"] = str(path)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline ambience analysis (ohne Referenz-WAV, nur numpy + scipy).",
    )
    parser.add_argument("atmosphere_wav", type=Path, help="Pfad zur Stereo-Atmosphären-WAV")
    parser.add_argument("--json", action="store_true", help="Ausgabe als JSON")
    args = parser.parse_args(argv)

    if not args.atmosphere_wav.is_file():
        print(f"ERR: Datei nicht gefunden: {args.atmosphere_wav}", file=sys.stderr)
        return 2

    res = check_atmosphere_file(args.atmosphere_wav)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    m = res["metrics"]
    veto_str = ", ".join(res["vetoes"]) if res["vetoes"] else "NONE"
    print(f"Status: {res['status']} | Score: {res['final_score']:.2f}% (raw: {res['raw_score']:.2f}%) | Vetoes: {veto_str} | Dur: {res['duration_sec']:.1f}s")
    print(
        f"Bands: low={m['low_band_ratio']*100:.1f}% | speech(600-3k)={m['speech_band_ratio_600_3000hz']*100:.1f}% | high={m['high_band_ratio']*100:.1f}%"
    )
    print(
        f"Motion/Space: flux_med={m['flux_median']:.4f} | flux_p99={m['flux_p99']:.4f} (ratio={m['onset_spike_ratio']:.2f}) | "
        f"period={m['env_periodicity_0_25_4s']:.3f} | iacc={m['iacc_1ms']:.3f} | corr={m['stereo_corr_zero_lag']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
