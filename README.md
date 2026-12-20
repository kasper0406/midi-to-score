# Midi-to-Score

**Midi-to-Score** is a **6.17M-parameter** (`~12.35 MB` FP16) factored neural symbolic piano sheet-music scorer in [JAX](https://github.com/jax-ml/jax) & [Flax NNX](https://flax.readthedocs.io/), paired with a unified **Rust scoring engine & C ABI workspace** (`crates/`, exposed to Python via `scorer._native` and to Swift/iOS via `crates/score-ffi` + `ios/MidiToScore/`). Given solo-piano MIDI notes and sustain pedals — either clean MIDI or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) (`v0.5.0` `--finger-release` or acoustic `v0.4.0` / `v0.5.0`) — it jointly infers expressive beats, downbeats, multi-metre time signatures, quantized note onsets/durations (undoing sustain-pedal extension), grand-staff LH/RH assignment, within-staff voices, mid-piece **key-signature changes**, **section tempo changes**, **per-staff clef changes** (`G2 ↔ F4`), **pickup measures**, and audio-sync-preserving **silence trimming**, exporting MusicXML 3.1 validated against the MusicXML 3.1 DTD.

All four neural graphs export to clean, static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) ready for on-device **Core ML / Apple Neural Engine** conversion, while the Rust reconciler solves a full 5-minute piece in milliseconds and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas) for iOS/iPadOS sheet editing.

> **Scope & Status (`v0.4.0`):** Trained for solo piano across **1,057 unique canonical classical works** (`~4,700` real performances + `20,000` anti-leakage-filtered PDMX scores, including expressive rubato, `audio-to-midi v0.5.0 --finger-release`, sustain-extended acoustic transcriptions, and imperfect/learner playing).

---

## Benchmarks (`v0.4.0` — 120 Blind Held-Out `(n)ASAP` Pieces)

Evaluated on **120 held-out `(n)ASAP` MAESTRO `validation + test` performances** (`60` unseen canonical works; `N = 120` beat/metre/key, `N = 81` robust-aligned note metrics), on frozen **`audio-to-midi v0.5.0 --finger-release`** audio transcriptions and **clean MIDI**:

| Metric | **`v0.5.0 --finger-release`** | **`clean_midi`** | Oracle BeatGrid (`v0.5.0`, M2 upper bound) |
|---|---:|---:|---:|
| **Beat F1** (±70 ms, `mir_eval`) | **87.0%** | **86.3%** | 100.0% |
| — *Metronomic / Moderate / Rubato Beat F1* | **94.6% / 84.1% / 80.4%** | **91.9% / 84.3% / 81.4%** | 100.0% |
| **Beat CMLt / AMLt** | **74.9% / 76.0%** | **74.5% / 75.6%** | 100.0% |
| **Downbeat F1** (±70 ms) | **73.1%** | **73.5%** | 100.0% |
| **Time Signature Exact / BPB** | **69.2% / 75.8%** | **70.0% / 76.7%** | 100.0% |
| **Per-Beat Pulse Grouping / Written-TS** | **75.9% / 70.5%** | **74.7% / 70.3%** | 100.0% |
| **Beat `1×` Occupancy / `0.5×` Lock** | **82.3% / 4.3%** | **81.5% / 3.1%** | 100.0% / 0.0% |
| **Bar-Preserving Strict Placement** | **32.0%** | **32.9%** | — |
| **Key Signature Exact / ±1 Fifth** | **90.8% / 92.5%** | **90.0% / 91.7%** | 91.4% / 93.8% |
| **Onset Sub-beat / IOI Acc** | **67.4% / 93.4%** | **69.1% / 94.1%** | **88.8% / 97.1%** |
| **Duration Acc (Strict)** | **67.4%** (`65.2%` pedal) | **70.3%** (`68.3%` pedal) | **89.3%** (`87.0%` pedal) |
| **Duration Acc (Scale-inv)** | **82.5%** | **83.7%** | **89.3%** |
| **Staff / Voice Consistency** | **93.6% / 87.3%** | **93.6% / 87.5%** | **93.4% / 87.3%** |
| **Pitch Spelling Accuracy** | **93.5%** | **93.5%** | **93.5%** |
| **MUSTER-proxy MeanER** (↓ better) | **7.72%** | **7.32%** | **6.01%** (`5.95%` clean) |
| **Mean Runtime / Piece** (steady-state GPU+Rust) | **0.54 s** | **0.71 s** | — |

On 7 unseen real-world piano recordings (concert recordings, film/pop, Liszt *La Campanella* `6/8` G♯ minor, Chopin *Nocturne Op. 9 No. 2* `12/8` E♭ major, Debussy *Clair de Lune* `9/8` D♭ major, and an amateur iPhone recording of *Clair de Lune* `9/8` D♭ major): **7/7 valid DTD-checked MusicXML 3.1**, `0.30–0.92 s/piece` on GPU.

---

## Architecture (`6.17M` Total Parameters Across 4 Static Core ML Graphs)

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Silence Trim (0.35 s pre-roll)<br/>Preserves Pickups + Audio Sync"] --> B["Model 1 v8: Beat Tracker (4.26M)<br/>25 Hz Local (30.7 s, 284-ch w/ Cluster Periodicity)<br/>+ 1.56 Hz Pos-Aware Global (122.9 s, 64-ch)"]
    B --> C["Unified Rust Engine (`crates/`)<br/>Semi-Markov Reconciler + State-Machine Session<br/>Anchor-Tempo + Missed-Beat Penalty + Rubato ±5 Bins"]
    C --> D["BeatMetreTransformer v4 (0.70M)<br/>Whole-Piece 1024-Beat (96-ch Contour/Rhythm/V→I)<br/>Dwell & Boundary-Gated Metre DP"]
    D --> E["Two-Pass Note Refiner v2 (1.22M)<br/>Pass 1 (0.52M): Onset · Staff · Scale<br/>→ Per-Staff OOF Features →<br/>Pass 2 (0.70M): Coupled Dur · 514-ch Voice Pointer · PS13"]
    E --> F["Deterministic Engraving Layer<br/>Mid-Piece Key / Tempo / Clef DP<br/>→ Validated MusicXML 3.1"]
```

- **Model 1 v8 — `SymbolicBeatTrackerNNX` (`4,259,797` params):** `25 Hz` (`768` tokens) local RoPE Transformer over `284` channels (piano roll + 49-lag comb periodicity + 12-lag rubato-invariant onset-cluster periodicity + sub-harmonic ratios + bass/mid/treble register-separated IOI salience + tempo-adaptive chroma self-similarity) fused with a centered `122.88 s` (`192 × 64` max+mean) position-aware global phrase branch, trained on `1,057` real canonical works + `48%` rare-metre-balanced PDMX synthesis.
- **Unified Rust Workspace (`crates/`):** Modular Rust workspace (`score-domain`, `score-features`, `score-rhythm`, `score-decode`, `score-engraving`, `score-engine`, `score-baseline`, `score-python`, and Python-free `crates/score-ffi`) implementing feature extraction, candidate-thinned semi-Markov beat/metre reconciliation (`block_size=4`, `beam_width=32`, anchor-tempo drift control, interior missed-beat penalty, built-in trailing-silence tail-stop, confidence-gated `±5`-bin rubato transitions, global bar-phase Viterbi alignment, Top-K hypothesis reranking, `UserOverrideLock` support; notation-only key-signature / per-staff clef locks via `NotationLock`, see `MTS_LockKind` in `crates/score-ffi/include/midi_to_score.h`), Model 2 decoders, deterministic MusicXML 3.1 engraving, and resume-driven model scheduling.
- **Global Metre & Phase — `BeatMetreTransformerNNX` v4 (`695,072` params):** 4-layer beat-synchronous RoPE Transformer over up to `1024` beats (`96` per-beat rhythmic/harmonic/accompaniment-contour/rhythm-histogram lag `1..16`, `V→I` bass arrival, pickup, and Model 1 posterior features), trained on real Model 1 v8 predicted grids across `1,057` works, driving a dwell-constrained (`min_dwell_bars=6`) & Model 1 `ts_change_probs` boundary-gated whole-piece downbeat, pulse-grouping, and written time-signature (`18` classes) Viterbi refiner.
- **Two-Pass Model 2 v2 — `TwoPassNoteRefinerNNX` (`1,218,997` params, `d=144`, `FFN 2×`):**
  - **Pass 1 (`0.52M`):** 3-layer RoPE Transformer on `512`-note windows `[1, 512, 64]` → quantized onset (`29` classes, incl. `±1/12`), LH/RH staff, and `0.5×/1×/2×` written-scale check, decoded via chord-clustered beat-subdivision DP & physical hand-span Viterbi.
  - **Pass 2 (`0.70M`):** 4-layer RoPE Transformer on `512`-note per-staff-conditioned windows `[1, 512, 84]` fine-tuned with out-of-fold Pass-1 predictions → written duration (`25` classes + `duration_log_q`), full-window causal bilinear voice pointer (`514` classes via static `einsum` + 16 distance-bucket biases, decoded with a 3-lane per-staff voice beam and coupled voice-duration sustain-pedal decoder), and optional neural diatonic pitch spelling (`7` steps; boundary-clipped key-aware `ps13` spelling used by default).
- **Deterministic Engraving & Audio-Sync Features:**
  - **Mid-piece key-signature changes** (`estimate_key_segments`): 24-key dwell-constrained Viterbi ignoring brief tonicizations and relative major/minor redundancy, with boundary-isolated `ps13` spelling and per-measure accidental state tracking.
  - **Mid-piece section tempo changes** (`estimate_tempo_segments`): vectorized delayed-PELT segmentation in log quarter-BPM ignoring rubato/fermatas, emitting pulse-accurate metronome glyphs and unrounded `<sound tempo>`.
  - **Mid-piece per-staff clef changes** (`estimate_clef_segments`): duration-normalized ledger-line Viterbi (`G2 ↔ F4`) with rest-gap hysteresis and MusicXML 3.1 DTD-validated `<attributes>` merging.
  - **Silence trimming & pickup preservation** (`scorer/silence.py`): strips leading/trailing recording silence (retaining a `0.35 s` clean pre-roll so anacrusis/pickup measures stay intact) and restores exact wall-clock audio timestamps on output.

---

## Pre-trained Models (`v0.4.0`)

Download `MidiToScore_v0.4.0.tgz` from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases) and unpack it in the repo root:

```bash
tar -xzf MidiToScore_v0.4.0.tgz
```

This creates:
- `checkpoints/model1_beat_tracker.pkl` — Model 1 v8 weights + calibrated reconciler config (`4.26M` params)
- `checkpoints/beat_metre_transformer.pkl` — `BeatMetreTransformerNNX` v4 weights (`0.70M` params)
- `checkpoints/model2_note_refiner.pkl` — `TwoPassNoteRefinerNNX` v2 weights (`1.22M` params)
- `stablehlo/model1_beat_tracker.mlir`, `stablehlo/beat_metre_transformer.mlir`, `stablehlo/model2_pass1.mlir`, `stablehlo/model2_pass2.mlir` — Portable FP32 StableHLO graphs (`0 while/gather/scatter/custom_call`)
- `stablehlo/runtime_config.json` — Calibrated iOS/Core ML runtime configuration (event calibration, reconciler config, BeatMetre refiner defaults, tensor shapes)
- `MANIFEST.json` — SHA-256 checksums and exact tensor I/O signatures

---

## Setup

```bash
# 1. Install JAX for your platform (CPU or CUDA), then Python dependencies
pip install jax
pip install -r requirements.txt

# 2. Build the unified Rust extension (`scorer._native`) from the root workspace (requires Rust + maturin)
pip install maturin
maturin develop --release
```

---

## Usage

### Score a MIDI File to MusicXML 3.1

```bash
# Standard MIDI or audio-to-midi v0.5.0 `--finger-release --emit-pedal-cc` (key-held note offsets)
python score_midi.py input.mid --output output.musicxml --validate

# MIDI produced by audio-to-midi acoustic mode (sustain-extended sounding offsets)
python score_midi.py transcribed.mid --sustain-extended --output output.musicxml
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
| **Model 1 (`model1_beat_tracker`)** | `x (1, 1536, 284)`, `valid_mask (1, 1536)`, `x_global (1, 192, 64)`, `global_mask (1, 192)` | `event_logits (1, 1536, 3)`, `grouping_logits (1, 768, 10)`, `ibi_logits (1, 1536, 49)`, `phase_sc (1, 1536, 2)`, `subbeat_logits (1, 1536)`, `subframe (1, 1536)`, `ts_change_logits (1, 768)`, `written_ts_logits (1, 768, 18)` |
| **BeatMetre (`beat_metre_transformer`)** | `x (1, 1024, 96)` (`x_beats` in Core ML), `valid_mask (1, 1024)` | `downbeat_logits (1, 1024)`, `grouping_logits (1, 1024, 10)`, `octave_logits (1, 1024, 3)`, `written_ts_logits (1, 1024, 18)` |
| **Model 2 Pass 1 (`model2_pass1`)** | `x (1, 512, 64)`, `valid_mask (1, 512)` | `onset_logits (1, 512, 29)`, `scale_logits (1, 3)`, `staff_logits (1, 512, 2)` |
| **Model 2 Pass 2 (`model2_pass2`)** | `x (1, 512, 84)`, `valid_mask (1, 512)` | `duration_log_q (1, 512)`, `duration_logits (1, 512, 25)`, `spelling_logits (1, 512, 7)`, `voice_logits (1, 512, 514)` |

### Unified Rust C ABI & iOS 18 Swift Package (`crates/score-ffi` & `ios/MidiToScore`)

- `crates/score-ffi/` exports a complete, Python-free opaque-handle C ABI v1 (`crates/score-ffi/include/midi_to_score.h`) driving `score-engine` (`mts_engine_create`, `mts_session_from_events`, `mts_session_next` / `mts_session_submit`, `mts_session_take_result`, `mts_result_musicxml`, zero-model `mts_result_re_engrave_musicxml` and `mts_result_engrave` (MusicXML plus a layout JSON with printed-measure times, clefs and note identity), per-range metre evidence `mts_result_metre_evidence_json` (written time signatures and pulse groupings ranked by mean posterior, from the final BeatMetre run or the Model 1 fallback), and refcounted `MTS_Buffer` tensor leasing).
- `ios/MidiToScore/` provides the Swift 6 / iOS 18+ (`Core ML` + `SwiftPM`) wrapper (`MidiToScore`, `SessionRunner`, `CoreMLRunner`, `ScoreResult`, and `CMidiToScore`). On macOS with Xcode and Apple Rust targets installed (`aarch64-apple-ios`, `aarch64-apple-ios-sim`, `x86_64-apple-ios`), build `ios/MidiToScore/ScoreFFI.xcframework` via:

```bash
./scripts/build_xcframework.sh
```

Optional slices: `MTS_XCFW_SIM_ARCHS=arm64` builds only the Apple-silicon simulator slice (no `x86_64-apple-ios` target needed; default `"arm64 x86_64"`), and `MTS_XCFW_MACOS=0` leaves out the macOS slice (needed only for `swift test` on a Mac), e.g. `MTS_XCFW_SIM_ARCHS=arm64 MTS_XCFW_MACOS=0 ./scripts/build_xcframework.sh`.

Run all workspace Rust tests (`--offline` when cached) and the Linux C ABI smoke test:

```bash
cargo test --workspace
cargo build --release -p score-ffi
cc -Wall -Wextra -Werror -I crates/score-ffi/include crates/score-ffi/tests/c_abi_smoke.c target/release/libscore_ffi.a -lpthread -ldl -lm -o /tmp/mts_c_abi_smoke && /tmp/mts_c_abi_smoke && rm -f /tmp/mts_c_abi_smoke
```

### Tests

```bash
JAX_PLATFORMS=cpu python -m pytest -v scorer/tests/ scorer/m2/tests/
```

---

## License & Dataset Provenance

- **Code:** Licensed under the [MIT License](LICENSE).
- **`v0.4.0` Prototype Weights:** Trained on a strictly anti-leakage-verified blend of [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0), [PERiScoPe v1.1](https://github.com/CPJKU/periscope) (non-commercial research), [ATEPP v1.2](https://github.com/Boren-Xue/ATEPP) (CC BY 4.0), [Vienna 4x22](https://github.com/CPJKU/vienna4x22) (CC BY 4.0), and anti-leakage-filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0). Because `(n)ASAP` and `PERiScoPe` are non-commercial, the `v0.4.0` prototype weights are intended for research & prototyping only; commercial distribution requires retraining solely on CC-BY corpora (e.g. PDMX + ATEPP + Vienna 4x22 via `--external-license cc_by` with `(n)ASAP` excluded).
