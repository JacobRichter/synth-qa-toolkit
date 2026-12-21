# Psychoacoustic QA and Synthesis Routing Toolkit

This small offline research toolkit checks audio samples before model training, compares a reference recording with a synthesized candidate, and recommends a lightweight synthesis tier. It is an analysis toolkit, not a synthesizer: it does not render audio, train models, or include an audio engine.

## Why these checks exist

A single spectral similarity score can look very high while missing audible problems. A broad average can hide a narrow-band artifact, a static tone can resemble the average spectrum of a moving instrument, and an overly long tail can be masked by a good match earlier in the file. The evaluator combines several time and frequency views and applies explicit vetoes for these cases.

Many short, decaying or plucked sounds can be represented with simple procedural methods. A learned model is not automatically a better or more efficient choice. The advisor ranks procedural, DWTS-style wavetable, and DDSP-style methods from acoustic features and favors the lighter tier when scores are close.

## Features

1. **Pre-training sample QA** — checks `CLIPPING`, `REVERB_SUSPECT`, `HIGH_NOISE_FLOOR`, `SUB_RUMBLE`, `TRUNCATED_TAIL`, and `PITCH_DRIFT_OR_VIBRATO`.
2. **Physics-based three-tier advisor** — ranks `procedural`, `dwts`, and `ddsp`; batch routing chooses the lightest tier when it is within 15 normalized score points of the top score.
3. **Instrument-family psychoacoustic evaluation** — A-weighting, multi-resolution ERB-STFT, attack/decay, asymmetric artifact penalty, modulation, and three hard vetoes: `VETO_HI_ARTIFACTS`, `VETO_STATIC_SYNTH`, and `VETO_HANGING_TAIL`.
4. **Batch audit and routing export** — recursively audits WAV folders, optionally evaluates matched candidates, writes a CSV summary, and can emit a deterministic `synthesis_routing.json` manifest.
5. **Optional atmosphere check** — evaluates stereo ambience without requiring a reference file.

## Requirements

- Python 3.10 or newer
- NumPy
- SciPy
- Pytest to run the test suite

The analysis code uses only NumPy, SciPy, and Python's standard library. Processing is local; no network access is used. Pytest is a development-only test dependency and is not included in `requirements.txt`.

The advisor's normalized scores are relative shares of its three heuristic method scores. They sum to approximately 1 and are not probabilities, confidence values, or measured audio similarity.

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

## Quickstart

Generate two short synthetic WAVs. No external samples are needed:

```bash
python - <<'PY'
import numpy as np
from scipy.io import wavfile

sr = 22050
t = np.arange(int(1.2 * sr)) / sr
for name, f0 in (("reference", 220.0), ("candidate", 223.0)):
    env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (1.2 - t) / 0.08)
    x = 0.4 * env * (np.sin(2 * np.pi * f0 * t) + 0.18 * np.sin(4 * np.pi * f0 * t))
    stereo = np.column_stack((x, 0.95 * x))
    wavfile.write(f"{name}.wav", sr, np.round(stereo * 32767).astype(np.int16))
PY
```

Check a source sample and get a ranked recommendation:

```bash
python src/recommend_synthesis.py reference.wav --json
```

A shortened example of the JSON structure (score values depend on the input sample):

```json
{
  "recommendation": {
    "recommended_id": "procedural",
    "runner_up_id": "dwts",
    "scores_raw": {"procedural": 0.62, "dwts": 0.41, "ddsp": 0.16},
    "scores_normalized": {"procedural": 0.521, "dwts": 0.345, "ddsp": 0.134}
  },
  "ranking": [
    {"id": "procedural", "score": 0.62, "score_normalized": 0.521},
    {"id": "dwts", "score": 0.41, "score_normalized": 0.345},
    {"id": "ddsp", "score": 0.16, "score_normalized": 0.134}
  ]
}
```

Compare the two WAV files:

```bash
python src/eval_instrument.py reference.wav candidate.wav --group struck_strings --json
```

Audit a folder and write a CSV plus a routing manifest:

```bash
mkdir -p samples candidates
cp reference.wav samples/reference.wav
cp candidate.wav candidates/reference.wav
python src/batch_audit.py samples \
  --group struck_strings \
  --synth-dir candidates \
  --csv qa-summary.csv \
  --output synthesis_routing.json \
  --apply
```

Run the optional stereo ambience check:

```bash
python src/atmosphere_check.py reference.wav --json
```

Run the unit tests:

```bash
python -m pytest -q
```

## Batch manifest behavior

The batch tool assigns the filename stem as `instrument_id`; it does not know about a product catalogue. `family_group` comes from `--group` and is applied to each WAV in that scan. The manifest contains the sample QA result, method ranking, selected tier, concrete engine class, and a `blocked` flag. Samples with `REJECT` remain visible in the report but have no active tier and are blocked. The JSON manifest is printed by default; `--apply` writes it to `--output`. CSV output is written whenever `--csv` is provided.

The `--synth-dir` tree should mirror the input folder. A file is evaluated only when a candidate with the same relative path exists. Evaluation uses the same group selected for the scan.

## Scope and status

This is a lightweight R&D and QA toolkit. It provides acoustic heuristics, a family-weighted evaluator, and routing metadata. It has no synthesis engine, no neural model, no training code, and no bundled audio or model data. Recommendations should be treated as evidence for engineering decisions, not as a substitute for listening tests or instrument-specific validation.
