# Midi-to-Score

**Midi-to-Score** is a **6.16M-parameter** (`~12.3 MB` FP16) factored neural symbolic piano sheet-music scorer in [JAX](https://github.com/jax-ml/jax) & [Flax NNX](https://flax.readthedocs.io/), paired with a shared **Rust semi-Markov Viterbi reconciler** (`scorer/rust_reconciler`, PyO3 + C ABI v4). Given solo-piano MIDI notes and sustain pedals — either clean MIDI or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) (`v0.5.0` `--finger-release` or acoustic `v0.4.0` / `v0.5.0`) — it jointly infers expressive beats, downbeats, multi-metre time signatures, quantized note onsets/durations (undoing sustain-pedal extension), grand-staff LH/RH assignment, within-staff voices, mid-piece **key-signature changes**, **section tempo changes**, **per-staff clef changes** (`G2 ↔ F4`), **pickup measures**, and audio-sync-preserving **silence trimming**, exporting MusicXML 3.1 validated against the MusicXML 3.1 DTD.

All four neural graphs export to clean, static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) ready for on-device **Core ML / Apple Neural Engine** conversion, while the Rust reconciler solves a full 5-minute piece in **`16.2 ms`** and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas) for iOS/iPadOS sheet editing.

> **Scope & Status (`v0.3.0`):** Trained for solo piano (including expressive rubato, `audio-to-midi v0.5.0 --finger-release`, sustain-extended acoustic transcriptions, and imperfect/learner playing).

---

## Benchmarks (`v0.3.0` — 120 Blind Held-Out `(n)ASAP` Pieces)

Evaluated on **120 held-out `(n)ASAP` MAESTRO `validation + test` performances** (`60` unseen canonical works; `N = 120` beat/metre/key, `N = 81` robust-aligned note metrics), on frozen **`audio-to-midi v0.5.0 --finger-release`** audio transcriptions and **clean MIDI**:

| Metric | **`v0.5.0 --finger-release`** | **`clean_midi`** | Oracle BeatGrid (`v0.5.0`, M2 upper bound) |
|---|---:|---:|---:|
| **Beat F1** (±70 ms, `mir_eval`) | **82.9%** | **83.6%** | 100.0% |
| — *Metronomic / Moderate / Rubato Beat F1* | **90.0% / 81.2% / 75.7%** | **90.3% / 83.2% / 75.6%** | 100.0% |
| **Beat CMLt / AMLt** | **67.3% / 69.7%** | **68.6% / 71.3%** | 100.0% |
| **Downbeat F1** (±70 ms) | **64.3%** | **65.3%** | 100.0% |
| **Time Signature Exact / BPB** | **61.7% / 68.3%** | **62.5% / 69.2%** | 100.0% |
| **Per-Beat Pulse Grouping / Written-TS** | **59.6% / 57.2%** | **59.1% / 56.5%** | 100.0% |
| **Beat `1×` Occupancy / `0.5×` Lock** | **75.2% / 5.3%** | **76.6% / 5.6%** | 100.0% / 0.0% |
| **Bar-Preserving Strict Placement** | **21.2%** | **24.2%** | — |
| **Key Signature Exact / ±1 Fifth** | **89.2% / 91.7%** | **88.3% / 91.7%** | 92.6% / 95.1% |
| **Onset Sub-beat / IOI Acc** | **62.3% / 92.1%** | **61.3% / 91.5%** | **88.5% / 97.1%** |
| **Duration Acc (Strict)** | **65.2%** (`64.3%` pedal) | **63.7%** (`62.6%` pedal) | **87.4%** (`85.3%` pedal) |
| **Duration Acc (Scale-inv)** | **80.3%** | **79.6%** | **87.4%** |
| **Staff / Voice Consistency** | **93.5% / 86.3%** | **93.5% / 86.2%** | **93.5% / 86.4%** |
| **Pitch Spelling Accuracy** | **93.4%** | **93.5%** | **93.4%** |
| **MUSTER-proxy MeanER** (↓ better) | **8.49%** | **8.66%** | **6.45%** |
| **Mean Runtime / Piece** (steady-state GPU+Rust) | **0.36 s** | **0.53 s** | — |

On 7 unseen real-world piano recordings (concert recordings, film/pop, Liszt *La Campanella*, Chopin *Nocturne Op. 9 No. 2*, and an amateur iPhone recording of *Clair de Lune*): **7/7 valid DTD-checked MusicXML 3.1**, `1.02–1.43 s/piece` on CPU.

---

## Architecture (`6.16M` Total Parameters Across 4 Static Core ML Graphs)

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Silence Trim (0.35 s pre-roll)<br/>Preserves Pickups + Audio Sync"] --> B["Model 1 v6: Beat Tracker (4.26M)<br/>25 Hz Local (30.7 s, 272-ch Periodicity)<br/>+ 1.56 Hz Pos-Aware Global (122.9 s, 64-ch)"]
    B --> C["Rust Semi-Markov Reconciler<br/>(PyO3 + C ABI v4, 16.2 ms / 5 min)<br/>Rubato ±5 Bins + Subbeat Scoring"]
    C --> D["BeatMetreTransformer v3 (0.69M)<br/>Whole-Piece 1024-Beat Global<br/>Dwell & Boundary-Gated Metre DP"]
    D --> E["Two-Pass Note Refiner Slim (1.21M)<br/>Pass 1 (0.52M): Onset · Staff · Scale<br/>→ Per-Staff OOF Features →<br/>Pass 2 (0.70M): Dur · Beam-6 Voice · PS13"]
    E --> F["Deterministic Engraving Layer<br/>Mid-Piece Key / Tempo / Clef DP<br/>→ Validated MusicXML 3.1"]
```

- **Model 1 v6 — `SymbolicBeatTrackerNNX` (`4,255,957` params):** `25 Hz` (`768` tokens) local RoPE Transformer over `272` channels (piano roll + 49-lag comb periodicity + sub-harmonic ratios + bass/mid/treble register-separated IOI salience + tempo-adaptive chroma self-similarity) fused with a centered `122.88 s` (`192 × 64` max+mean) position-aware global phrase branch, trained with prior-calibrated Focal BCE, auxiliary `subbeat_logits`, and 40% global dropout.
- **Shared Rust Semi-Markov Reconciler (`scorer/rust_reconciler/`):** Candidate-thinned DP (`block_size=4`, `beam_width=32`) with confidence-gated `±5`-bin rubato transitions, `subbeat_probs` interior scoring, `0.5×` subdivision-rejecting phase scoring, global bar-phase Viterbi alignment, Top-K diverse hypothesis extraction, and full `UserOverrideLock` support (`scorer_reconcile_v4` C ABI).
- **Global Metre & Phase — `BeatMetreTransformerNNX` (`688,928` params):** 4-layer beat-synchronous RoPE Transformer over up to `1024` beats (`48` per-beat rhythmic/harmonic/chroma self-similarity features), trained on real Model 1 predicted grids and emissions, driving a dwell-constrained (`min_dwell_bars=6`) & Model 1 `ts_change_probs` boundary-gated whole-piece downbeat, pulse-grouping, and written time-signature (`18` classes) Viterbi refiner.
- **Two-Pass Model 2 — `TwoPassNoteRefinerNNX` (`1,214,373` params, `d=144`, `FFN 2×`):**
  - **Pass 1 (`0.52M`):** 3-layer RoPE Transformer on `512`-note windows `[1, 512, 64]` → quantized onset (`29` classes, incl. `±1/12`), LH/RH staff, and `0.5×/1×/2×` written-scale check, decoded via chord-clustered beat-subdivision DP & physical hand-span Viterbi.
  - **Pass 2 (`0.70M`):** 4-layer RoPE Transformer on `512`-note per-staff-conditioned windows `[1, 512, 84]` fine-tuned with out-of-fold Pass-1 predictions → written duration (`25` classes + `duration_log_q`), persistent-lane voice affinity (`34` classes) decoded with a per-staff `beam=6` held-note Viterbi decoder, and optional neural diatonic pitch spelling (`7` steps; boundary-clipped key-aware `ps13` spelling used by default).
- **Deterministic Engraving & Audio-Sync Features:**
  - **Mid-piece key-signature changes** (`estimate_key_segments`): 24-key dwell-constrained Viterbi ignoring brief tonicizations and relative major/minor redundancy, with boundary-isolated `ps13` spelling and per-measure accidental state tracking.
  - **Mid-piece section tempo changes** (`estimate_tempo_segments`): vectorized delayed-PELT segmentation in log quarter-BPM ignoring rubato/fermatas, emitting pulse-accurate metronome glyphs and unrounded `<sound tempo>`.
  - **Mid-piece per-staff clef changes** (`estimate_clef_segments`): duration-normalized ledger-line Viterbi (`G2 ↔ F4`) with rest-gap hysteresis and MusicXML 3.1 DTD-validated `<attributes>` merging.
  - **Silence trimming & pickup preservation** (`scorer/silence.py`): strips leading/trailing recording silence (retaining a `0.35 s` clean pre-roll so anacrusis/pickup measures stay intact) and restores exact wall-clock audio timestamps on output.

---

## Pre-trained Models (`v0.3.0`)

Download `MidiToScore_v0.3.0.tgz` from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases) and unpack it in the repo root:

```bash
tar -xzf MidiToScore_v0.3.0.tgz
```

This creates:
- `checkpoints/model1_beat_tracker.pkl` — Model 1 v6 weights + calibrated reconciler config (`4.26M` params)
- `checkpoints/beat_metre_transformer.pkl` — `BeatMetreTransformerNNX` v3 weights (`0.69M` params)
- `checkpoints/model2_note_refiner.pkl` — `TwoPassNoteRefinerNNX` slim weights (`1.21M` params)
- `stablehlo/model1_beat_tracker.mlir`, `stablehlo/beat_metre_transformer.mlir`, `stablehlo/model2_pass1.mlir`, `stablehlo/model2_pass2.mlir` — Portable FP32 StableHLO graphs (`0 while/gather/scatter/custom_call`)
- `stablehlo/runtime_config.json` — Calibrated iOS/Core ML runtime configuration (event calibration, reconciler config, BeatMetre refiner defaults, tensor shapes)
- `MANIFEST.json` — SHA-256 checksums and exact tensor I/O signatures

---

## Setup

```bash
# 1. Install JAX for your platform (CPU or CUDA), then Python dependencies
pip install jax
pip install -r requirements.txt

# 2. Build the Rust semi-Markov reconciler (requires Rust + maturin)
pip install maturin
cd scorer/rust_reconciler && maturin develop --release
```

---

## Usage

### Score a MIDI File to MusicXML 3.1

```bash
# Standard MIDI or audio-to-midi v0.5.0 `--finger-release --emit-pedal-cc` (key-held note offsets)
python score_midi.py input.mid --output output.musicxml --validate

# MIDI produced by audio-to-midi acoustic mode (sustain-extended sounding offsets)
python score_midi.py transcribed.mid --sustain-extended --output output.musicxml

# Optional: fold exact repeated sections (|: ... :| and 1st/2nd volta endings)
python score_midi.py input.mid --detect-repeats --output output.musicxml --validate
```

### Core ML Export (iOS / Apple Neural Engine)

On macOS (with `coremltools` and `stablehlo-coreml` installed), convert the unpacked StableHLO `.mlir` graphs directly to FP16 Core ML `.mlpackage` bundles:

```bash
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models
```

Or re-export directly from the JAX checkpoints:

```bash
JAX_PLATFORMS=cpu python -m scorer.m2.export_nnx \
  --model1-ckpt checkpoints/model1_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output-dir ./stablehlo
```

#### Exported Model Tensor Signatures

| Model | Inputs (`float32`) | Outputs (`float32`, exact graph order) |
|---|---|---|
| **Model 1 (`model1_beat_tracker`)** | `x (1, 1536, 272)`, `valid_mask (1, 1536)`, `x_global (1, 192, 64)`, `global_mask (1, 192)` | `event_logits (1, 1536, 3)`, `grouping_logits (1, 768, 10)`, `ibi_logits (1, 1536, 49)`, `phase_sc (1, 1536, 2)`, `subbeat_logits (1, 1536)`, `subframe (1, 1536)`, `ts_change_logits (1, 768)`, `written_ts_logits (1, 768, 18)` |
| **BeatMetre (`beat_metre_transformer`)** | `x_beats (1, 1024, 48)`, `valid_mask (1, 1024)` | `downbeat_logits (1, 1024)`, `grouping_logits (1, 1024, 10)`, `octave_logits (1, 1024, 3)`, `written_ts_logits (1, 1024, 18)` |
| **Model 2 Pass 1 (`model2_pass1`)** | `x (1, 512, 64)`, `valid_mask (1, 512)` | `onset_logits (1, 512, 29)`, `scale_logits (1, 3)`, `staff_logits (1, 512, 2)` |
| **Model 2 Pass 2 (`model2_pass2`)** | `x (1, 512, 84)`, `valid_mask (1, 512)` | `duration_log_q (1, 512)`, `duration_logits (1, 512, 25)`, `spelling_logits (1, 512, 7)`, `voice_logits (1, 512, 34)` |

### Rust Reconciler C ABI (Swift / iOS)

`scorer/rust_reconciler/src/ffi.rs` exports `scorer_reconcile_v4` (C ABI v4) via `extern "C"` for building an iOS static library / `xcframework` (`aarch64-apple-ios`) with zero Python runtime dependency. Run Rust unit tests with:

```bash
cd scorer/rust_reconciler && cargo test --no-default-features
```

### Tests

```bash
JAX_PLATFORMS=cpu python -m pytest -v scorer/tests/ scorer/m2/tests/
```

---

## License & Dataset Provenance

- **Code:** Licensed under the [MIT License](LICENSE).
- **`v0.3.0` Prototype Weights:** Trained on a blend of work-disjoint [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0) and anti-leakage-filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0). Because `(n)ASAP` is non-commercial, the `v0.3.0` prototype weights are intended for research & prototyping only; commercial distribution should retrain on PDMX-only + synthetic rubato.
