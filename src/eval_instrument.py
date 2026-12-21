#!/usr/bin/env python3
"""Instrument-family psychoacoustic evaluation (`eval_instrument.py`).

Bewertet Referenz- vs. Synthese-WAV ausschließlich mit `numpy` + `scipy`:
  1. RMS-Angleichung + IEC 61672 A-Weighting Pre-Emphasis (Wright & Välimäki)
  2. Multi-Resolution ERB-STFT (40 ERB-Bänder, FFT 256/1024/4096)
  3. Attack-Präzision (erste 50 ms ab Onset, Kurzzeit-STFT)
  4. Decay-Verlauf (Median-Log-RMS-Fehler in 50-ms-Fenstern)
  5. Asymmetrische Artefakt-Metrik (PEAQ: hinzugefügte Störenergie 2.5× stärker)
  6. Lebendigkeit / Modulation (IQR-Verhältnis der Spectral Variation)
  7. 5 spezialisierte Gruppen-Profile + 3 harte Veto-Gates

Usage:
    .venv/bin/python tools/eval_instrument.py <ref.wav> <synth.wav> --group <gruppe> [--json]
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
from scipy.signal import bilinear_zpk, resample_poly, sosfilt, zpk2sos

GROUP_PROFILES: dict[str, dict[str, Any]] = {
    "struck_strings": {
        "weights": {"erb_stft": 0.30, "attack": 0.25, "decay": 0.20, "asym_noise": 0.15, "modulation": 0.10},
        "sustained_veto": False,
    },
    "plucked_strings": {
        "weights": {"erb_stft": 0.25, "attack": 0.30, "decay": 0.20, "asym_noise": 0.15, "modulation": 0.10},
        "sustained_veto": False,
    },
    "bowed_strings": {
        "weights": {"erb_stft": 0.20, "attack": 0.10, "decay": 0.10, "asym_noise": 0.25, "modulation": 0.35},
        "sustained_veto": True,
    },
    "winds": {
        "weights": {"erb_stft": 0.25, "attack": 0.15, "decay": 0.10, "asym_noise": 0.25, "modulation": 0.25},
        "sustained_veto": True,
    },
    "mallets_percussion": {
        "weights": {"erb_stft": 0.30, "attack": 0.25, "decay": 0.20, "asym_noise": 0.20, "modulation": 0.05},
        "sustained_veto": False,
    },
}

DEFAULT_THRESHOLDS: dict[str, float] = {
    "veto_hi_artifacts": 1.80,
    "veto_static_synth": 0.40,
    "veto_hanging_tail_mult": 3.0,
    "veto_hanging_tail_floor": 0.015,
}


def load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    """Liest PCM (8/16/24/32-bit) oder Float-WAV als Mono float64."""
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
        mono = np.mean(arr, axis=1)
        return np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0), int(sr)
    except wave.Error:
        sr, data = wavfile.read(str(path))
        arr = np.asarray(data, dtype=np.float64)
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            arr = arr / max(abs(info.min), info.max)
        mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
        return np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0), int(sr)


def a_weighting_sos(sr: int) -> np.ndarray:
    """Exaktes digitales IEC 61672 A-Weighting-Filter (0 dB @ 1 kHz)."""
    f1 = 20.598997
    f2 = 107.65265
    f3 = 737.86223
    f4 = 12194.217
    w1, w2, w3, w4 = (2.0 * np.pi * f for f in (f1, f2, f3, f4))
    z_a = np.array([0.0, 0.0, 0.0, 0.0])
    p_a = np.array([-w1, -w1, -w2, -w3, -w4, -w4])
    # Normierung auf 0 dB bei 1000 Hz im Analogbereich
    s_1k = 1j * 2.0 * np.pi * 1000.0
    h_1k = np.prod(s_1k - z_a) / np.prod(s_1k - p_a)
    k_a = float(1.0 / abs(h_1k))
    z_d, p_d, k_d = bilinear_zpk(z_a, p_a, k_a, fs=float(sr))
    return zpk2sos(z_d, p_d, k_d)


def _hz_to_erb(f: np.ndarray | float) -> np.ndarray | float:
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))


def _erb_to_hz(e: np.ndarray | float) -> np.ndarray | float:
    return (10.0 ** (np.asarray(e, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def erb_filterbank(n_fft: int, sr: int, n_bands: int = 40, f_min: float = 50.0, f_max: float = 16000.0) -> np.ndarray:
    """40-Band-ERB-Filterbank nach Glasberg & Moore (1990)."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    f_hi = min(f_max, sr * 0.46)
    edges = _erb_to_hz(np.linspace(float(_hz_to_erb(f_min)), float(_hz_to_erb(f_hi)), n_bands + 2))
    fb = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    for b in range(n_bands):
        lo, c, hi = edges[b], edges[b + 1], edges[b + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        dn = (hi - freqs) / max(hi - c, 1e-9)
        tri = np.maximum(0.0, np.minimum(up, dn))
        s = float(np.sum(tri))
        if s > 1e-12:
            fb[b] = tri / s
        else:
            fb[b, int(np.argmin(np.abs(freqs - c)))] = 1.0
    return fb


def stft_mag(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    win = np.hanning(n_fft)
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, n_fft), strides=strides)
    return np.abs(np.fft.rfft(frames * win[None, :], axis=1))


def find_onset(x: np.ndarray, sr: int, thresh_ratio: float = 0.02) -> int:
    pk = float(np.max(np.abs(x)) + 1e-12)
    idx = np.flatnonzero(np.abs(x) >= thresh_ratio * pk)
    if len(idx) == 0:
        return 0
    return max(0, int(idx[0]) - int(0.002 * sr))


def spectral_variation_iqr(x: np.ndarray, sr: int) -> float:
    """IQR der Spectral Variation (1 - cos-Ähnlichkeit aufeinanderfolgender Frames)."""
    n_fft = 1024 if len(x) >= 1024 else 256
    hop = max(64, n_fft // 4)
    mag = stft_mag(x, n_fft, hop)
    frame_e = np.mean(mag ** 2, axis=1)
    active = frame_e > (float(np.max(frame_e)) * 1e-3)
    if np.sum(active) < 3:
        return 0.0
    ma = mag[active]
    norms = np.linalg.norm(ma, axis=1, keepdims=True) + 1e-12
    mn = ma / norms
    cos_sim = np.clip(np.sum(mn[1:] * mn[:-1], axis=1), 0.0, 1.0)
    sv = 1.0 - cos_sim
    q75, q25 = np.percentile(sv, [75, 25])
    return float(q75 - q25)


def evaluate_arrays(
    ref_raw: np.ndarray,
    syn_raw: np.ndarray,
    sr: int,
    group: str,
    *,
    align_onset: bool = True,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluiert zwei gleich getaktete Mono-Signale gegen das gewählte Gruppenprofil."""
    if group not in GROUP_PROFILES:
        raise ValueError(f"Unbekannte Gruppe '{group}'. Erlaubt: {sorted(GROUP_PROFILES)}")

    thr = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    prof = GROUP_PROFILES[group]
    weights: dict[str, float] = prof["weights"]
    sustained_veto: bool = bool(prof["sustained_veto"])

    # Längen angleichen (optional Onset-Alignment für Einzeltöne)
    if align_onset:
        r0 = find_onset(ref_raw, sr)
        s0 = find_onset(syn_raw, sr)
        ref_a = ref_raw[r0:]
        syn_a = syn_raw[s0:]
    else:
        ref_a = ref_raw
        syn_a = syn_raw

    n = min(len(ref_a), len(syn_a))
    if n < 256:
        raise ValueError("Signal zu kurz für Psychoakustik-Evaluation (< 256 Samples)")
    ref_a = ref_a[:n].astype(np.float64)
    syn_a = syn_a[:n].astype(np.float64)

    # 1. RMS-Angleichung (roh) -> Tail-Veto auf echtem, nicht A-bewertetem Signal
    ref_rms = float(np.sqrt(np.mean(ref_a ** 2))) + 1e-12
    syn_rms = float(np.sqrt(np.mean(syn_a ** 2))) + 1e-12
    ref_norm = ref_a / ref_rms
    syn_norm = syn_a / syn_rms

    # Tail-RMS der letzten 10 % (relativ zum Peak/RMS normiert auf RMS=0.1 damit Floor 0.015 sinnvoll bleibt)
    scale_to_ref_level = min(1.0, 0.1 / 1.0)  # Normierter Vergleichspegel RMS = 0.1 (-20 dBFS)
    ref_lvl = ref_norm * scale_to_ref_level
    syn_lvl = syn_norm * scale_to_ref_level
    tail_n = max(64, int(0.10 * n))
    ref_tail_rms = float(np.sqrt(np.mean(ref_lvl[-tail_n:] ** 2)))
    syn_tail_rms = float(np.sqrt(np.mean(syn_lvl[-tail_n:] ** 2)))

    # A-Weighting Pre-Emphasis (IEC 61672 / Wright & Välimäki)
    sos_a = a_weighting_sos(sr)
    ref_w = sosfilt(sos_a, ref_lvl)
    syn_w = sosfilt(sos_a, syn_lvl)
    # Re-normalize weighted RMS gently so global gain match holds perceptually too
    rw_rms = float(np.sqrt(np.mean(ref_w ** 2))) + 1e-12
    sw_rms = float(np.sqrt(np.mean(syn_w ** 2))) + 1e-12
    ref_w = ref_w * (0.1 / rw_rms)
    syn_w = syn_w * (0.1 / sw_rms)

    # 2. Multi-Resolution ERB-STFT (40 ERB-Bänder, 256 / 1024 / 4096)
    res_errors: list[float] = []
    sc_list: list[float] = []
    logmag_list: list[float] = []
    eps = 1e-5
    for n_fft in (256, 1024, 4096):
        hop = n_fft // 4
        fb = erb_filterbank(n_fft, sr, n_bands=40, f_min=50.0, f_max=16000.0)
        mr = stft_mag(ref_w, n_fft, hop) @ fb.T
        ms = stft_mag(syn_w, n_fft, hop) @ fb.T
        sc = float(np.linalg.norm(mr - ms) / (np.linalg.norm(mr) + 1e-12))
        lm = float(np.mean(np.abs(np.log(mr + eps) - np.log(ms + eps))))
        sc_list.append(sc)
        logmag_list.append(lm)
        # Kompakte kombinierte Fehlergröße
        res_errors.append(0.5 * sc + 0.5 * (lm / 2.5))
    erb_err = float(np.mean(res_errors))
    score_erb = float(np.clip(np.exp(-1.15 * erb_err), 0.0, 1.0))

    # 3. Attack-Präzision (erste 50 ms ab Onset, Kurzzeit-STFT n_fft=256)
    atk_start = 0 if align_onset else find_onset(ref_w, sr)
    atk_n = min(n - atk_start, max(256, int(0.050 * sr)))
    if atk_n < 256:
        atk_start = 0
        atk_n = min(n, max(256, int(0.050 * sr)))
    fb_atk = erb_filterbank(256, sr, n_bands=40, f_min=60.0, f_max=16000.0)
    ar = stft_mag(ref_w[atk_start : atk_start + atk_n], 256, 64) @ fb_atk.T
    as_ = stft_mag(syn_w[atk_start : atk_start + atk_n], 256, 64) @ fb_atk.T
    atk_sc = float(np.linalg.norm(ar - as_) / (np.linalg.norm(ar) + 1e-12))
    atk_lm = float(np.mean(np.abs(np.log(ar + eps) - np.log(as_ + eps))))
    atk_err = 0.5 * atk_sc + 0.5 * (atk_lm / 2.5)
    score_attack = float(np.clip(np.exp(-1.05 * atk_err), 0.0, 1.0))

    # 4. Decay-Verlauf (Median-Log-RMS-Fehler in 50-ms-Fenstern)
    win_n = max(64, int(0.050 * sr))
    n_win = max(1, n // win_n)
    rf = ref_lvl[: n_win * win_n].reshape(n_win, win_n)
    sf_ = syn_lvl[: n_win * win_n].reshape(n_win, win_n)
    r_db = 20.0 * np.log10(np.sqrt(np.mean(rf ** 2, axis=1)) + 1e-6)
    s_db = 20.0 * np.log10(np.sqrt(np.mean(sf_ ** 2, axis=1)) + 1e-6)
    active_w = r_db > (float(np.max(r_db)) - 45.0)
    if np.any(active_w):
        decay_med_db = float(np.median(np.abs(r_db[active_w] - s_db[active_w])))
    else:
        decay_med_db = float(np.median(np.abs(r_db - s_db)))
    score_decay = float(np.clip(np.exp(-decay_med_db / 9.0), 0.0, 1.0))

    # 5. Asymmetrische Artefakt-Metrik (PEAQ: hinzugefügte Störenergie 2.5× stärker bestraft)
    fb_1k = erb_filterbank(1024, sr, n_bands=40, f_min=50.0, f_max=16000.0)
    m_ref_1k = stft_mag(ref_w, 1024, 256)
    m_syn_1k = stft_mag(syn_w, 1024, 256)
    er_1k = m_ref_1k @ fb_1k.T
    es_1k = m_syn_1k @ fb_1k.T
    diff_1k = es_1k - er_1k
    excess = np.maximum(0.0, diff_1k)
    deficit = np.maximum(0.0, -diff_1k)
    asym_err = float(np.mean(2.5 * excess + 1.0 * deficit) / (float(np.mean(er_1k)) + 1e-9))
    score_asym = float(np.clip(np.exp(-0.90 * asym_err), 0.0, 1.0))

    # Hochton-Störenergie >= 4 kHz (VETO_HI_ARTIFACTS)
    freqs_1k = np.fft.rfftfreq(1024, 1.0 / sr)
    hi_mask = freqs_1k >= 4000.0
    if np.any(hi_mask):
        ref_hi = m_ref_1k[:, hi_mask]
        syn_hi = m_syn_1k[:, hi_mask]
        ref_hi_e = float(np.sum(ref_hi ** 2))
        syn_hi_e = float(np.sum(syn_hi ** 2))
        ref_tot_e = float(np.sum(m_ref_1k ** 2)) + 1e-12
        added_hi = np.maximum(0.0, syn_hi - ref_hi)
        # Magnitude-domain psychoacoustic floor: avoid near-zero denominators
        # for references whose fundamentals/partials sit below 4 kHz.
        denom_mag = max(float(np.mean(ref_hi)), 0.01 * float(np.mean(m_ref_1k)), 1e-12)
        hi_excess_4khz = float(np.mean(added_hi)) / denom_mag
        # Keep the energy diagnostic dimensionally consistent and apply the
        # analogous 1% total-energy floor.
        denom_hi_e = max(ref_hi_e, 0.01 * ref_tot_e)
        hi_energy_ratio = syn_hi_e / denom_hi_e
    else:
        hi_excess_4khz = 0.0
        hi_energy_ratio = 0.0

    # 6. Lebendigkeit / Modulation (IQR-Verhältnis der Spectral Variation)
    sv_iqr_ref = spectral_variation_iqr(ref_w, sr)
    sv_iqr_syn = spectral_variation_iqr(syn_w, sr)
    spec_var_iqr_ratio = sv_iqr_syn / max(sv_iqr_ref, 1e-6) if sv_iqr_ref > 1e-6 else (1.0 if sv_iqr_syn < 1e-4 else 2.0)
    # Symmetrische Bewertung im Log-Raum um 1.0 (ideal = 1.0)
    log_mod_dev = abs(np.log(max(spec_var_iqr_ratio, 1e-3)))
    score_mod = float(np.clip(np.exp(-1.15 * log_mod_dev), 0.0, 1.0))

    subscores = {
        "erb_stft": score_erb,
        "attack": score_attack,
        "decay": score_decay,
        "asym_noise": score_asym,
        "modulation": score_mod,
    }
    weighted_score = sum(weights[k] * subscores[k] for k in weights)

    # 7. Harte Veto-Gates
    vetoes: list[str] = []
    if hi_excess_4khz > thr["veto_hi_artifacts"]:
        vetoes.append("VETO_HI_ARTIFACTS")
    if sustained_veto and spec_var_iqr_ratio < thr["veto_static_synth"]:
        vetoes.append("VETO_STATIC_SYNTH")
    tail_limit = max(ref_tail_rms * thr["veto_hanging_tail_mult"], thr["veto_hanging_tail_floor"])
    if syn_tail_rms > tail_limit:
        vetoes.append("VETO_HANGING_TAIL")

    status = "REJECT" if vetoes else "PASS"
    final_score = 0.0 if vetoes else round(weighted_score * 100.0, 2)

    return {
        "status": status,
        "group": group,
        "sustained_veto": sustained_veto,
        "vetoes": vetoes,
        "vetos": vetoes,
        "final_score": final_score,
        "raw_weighted_score": round(weighted_score * 100.0, 2),
        "raw_score_before_veto": round(weighted_score * 100.0, 2),
        "subscores": {k: round(v * 100.0, 2) for k, v in subscores.items()},
        "components_pct": {k: round(v * 100.0, 2) for k, v in subscores.items()},
        "weights": weights,
        "diagnostics": {
            "sample_rate": sr,
            "aligned_samples": n,
            "duration_sec": round(n / float(sr), 3),
            "erb_sc_256_1024_4096": [round(v, 4) for v in sc_list],
            "erb_logmag_256_1024_4096": [round(v, 4) for v in logmag_list],
            "attack_err": round(atk_err, 4),
            "decay_median_db": round(decay_med_db, 3),
            "asym_noise_err": round(asym_err, 4),
            "hi_excess_4khz": round(hi_excess_4khz, 4),
            "hi_energy_ratio_4khz": round(hi_energy_ratio, 4),
            "spec_var_iqr_ref": round(sv_iqr_ref, 5),
            "spec_var_iqr_synth": round(sv_iqr_syn, 5),
            "spec_var_iqr_ratio": round(spec_var_iqr_ratio, 4),
            "ref_tail_rms": round(ref_tail_rms, 5),
            "synth_tail_rms": round(syn_tail_rms, 5),
            "tail_rms_ref": round(ref_tail_rms, 5),
            "tail_rms_syn": round(syn_tail_rms, 5),
            "tail_limit": round(tail_limit, 5),
        },
    }


def evaluate_files(
    ref_path: Path,
    synth_path: Path,
    group: str,
    *,
    align_onset: bool = True,
) -> dict[str, Any]:
    ref, sr_r = load_mono_wav(ref_path)
    syn, sr_s = load_mono_wav(synth_path)
    if sr_s != sr_r:
        from math import gcd
        g = gcd(sr_r, sr_s)
        syn = resample_poly(syn, sr_r // g, sr_s // g)
    res = evaluate_arrays(ref, syn, sr_r, group, align_onset=align_onset)
    res["ref_file"] = str(ref_path)
    res["synth_file"] = str(synth_path)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Instrument-family psychoacoustic evaluation (nur numpy + scipy) mit 5 Profilen & 3 Veto-Gates.",
    )
    parser.add_argument("ref_wav", type=Path, help="Pfad zur Referenz-WAV")
    parser.add_argument("synth_wav", type=Path, help="Pfad zur Synthese-WAV")
    parser.add_argument(
        "--group",
        required=True,
        choices=sorted(GROUP_PROFILES),
        help="Instrumentengruppe für Gewichtung & Veto-Regeln",
    )
    parser.add_argument("--no-align", action="store_true", help="Kein automatisches Onset-Alignment")
    parser.add_argument("--json", action="store_true", help="Ausgabe als JSON")
    args = parser.parse_args(argv)

    if not args.ref_wav.is_file() or not args.synth_wav.is_file():
        print("ERR: Referenz- oder Synthese-WAV nicht gefunden.", file=sys.stderr)
        return 2

    res = evaluate_files(args.ref_wav, args.synth_wav, args.group, align_onset=not args.no_align)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    d = res["diagnostics"]
    s = res["subscores"]
    veto_str = ", ".join(res["vetoes"]) if res["vetoes"] else "NONE"
    print(f"Status: {res['status']} | Group: {res['group']} | Final Score: {res['final_score']:.2f}% (raw: {res['raw_weighted_score']:.2f}%) | Vetoes: {veto_str}")
    print(
        f"Subscores: erb_stft={s['erb_stft']:.1f}% | attack={s['attack']:.1f}% | "
        f"decay={s['decay']:.1f}% | asym_noise={s['asym_noise']:.1f}% | modulation={s['modulation']:.1f}%"
    )
    print(
        f"Diagnostics: hi_excess_4khz={d['hi_excess_4khz']:.4f} | "
        f"spec_var_iqr_ratio={d['spec_var_iqr_ratio']:.4f} | "
        f"decay_med_db={d['decay_median_db']:.2f}dB | "
        f"ref_tail={d['ref_tail_rms']:.5f} | synth_tail={d['synth_tail_rms']:.5f} (lim={d['tail_limit']:.5f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
