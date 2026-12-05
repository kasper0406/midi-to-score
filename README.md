# Midi-to-Score

**Midi-to-Score** is a **6.54M-parameter** (`~13.1 MB` FP16) factored neural symbolic piano sheet-music scorer in [JAX](https://github.com/jax-ml/jax) & [Flax NNX](https://flax.readthedocs.io/), paired with a shared **Rust semi-Markov Viterbi reconciler** (`scorer/rust_reconciler`, PyO3 + C ABI v2). Given solo-piano MIDI notes and sustain pedals — either clean MIDI or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) (`v0.4.0`) — it jointly infers expressive beats, downbeats, multi-metre time signatures, quantized note onsets/durations (undoing sustain-pedal extension), grand-staff LH/RH assignment, within-staff voices, key signature, pitch spelling, and exports valid **MusicXML 3.1**.

Both neural models export to clean, static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) ready for on-device **Core ML / Apple Neural Engine** conversion, while the Rust reconciler solves a full 5-minute piece in **`6.4 ms`** and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas) for iOS/iPadOS sheet editing.

> **Scope & Status (`v0.0.1` Prototype):** Trained for solo piano (including expressive rubato, sustain-extended `audio-to-midi` outputs, and imperfect/learner playing). See [scorer/REPORT_M2.md](scorer/REPORT_M2.md) for the full benchmark breakdown, error analysis, and iOS integration roadmap.

---

## Benchmarks (`v0.0.1` — 120 Blind Held-Out `(n)ASAP` Pieces)

Evaluated on **120 held-out `(n)ASAP` MAESTRO `validation + test` performances** (`60` unseen canonical works; `N = 120` beat/metre/key, `N = 81` robust-aligned note metrics), comparing **clean MIDI** and frozen **`audio-to-midi v0.4.0`** audio transcriptions:

| Metric | Rule Baseline (M1, `v040`) | **Midi-to-Score `v0.0.1` (`v040`)** | **Midi-to-Score `v0.0.1` (`clean`)** | Oracle BeatGrid (`v040`, M2 upper bound) |
|---|---:|---:|---:|---:|
| **Beat F1** (±70 ms, `mir_eval`) | 45.1% | **78.8%** | **80.3%** | 100.0% |
| **Beat CMLt / AMLt** | 17.5% / 36.1% | **59.6% / 67.0%** | **62.8% / 69.0%** | 100.0% |
| **Downbeat F1** (±70 ms) | 22.8% | **61.0%** | **62.0%** | 100.0% |
| **Time Signature Exact / BPB** | 33.3% / 37.5% | **53.3% / 62.5%** | **51.7% / 64.2%** | 100.0% |
| **Per-Beat Pulse Grouping Acc** | — | **54.8%** | **59.7%** | 100.0% |
| **Key Signature Exact / ±1 Fifth** | 86.7% / 90.8% | **86.7% / 90.8%** | **89.2% / 92.5%** | 86.7% / 90.8% |
| **Onset Sub-beat Acc** (±1/16 beat) | 35.2% | **54.9%** | **57.8%** | **87.9%** |
| **Duration Acc (Scale-inv)** | 64.1% | **77.2%** | **77.8%** | **86.6%** |
| **Duration Acc (Strict)** | 48.6% | **55.6%** | **58.3%** | **86.5%** (`83.7%` under pedal) |
| **Staff Accuracy** (LH / RH) | 90.0% | **93.2%** | **93.1%** | **93.2%** |
| **Pitch Spelling Acc** (`ps13`) | 92.3% | **92.3%** | **92.2%** | 92.3% |
| **Within-Staff Voice Consistency** | 72.6% | **80.5%** | **81.0%** | **82.0%** |
| **MUSTER-proxy MeanER** (↓ better) | 15.2% | **10.6%** | **10.3%** | **7.5%** |
| **Mean Runtime / Piece** | 0.18 s (CPU) | **0.19 s** (GPU+Rust) | 0.19 s | — |

On 7 unseen real-world piano recordings (concert recordings, film/pop, Liszt *La Campanella*, Chopin *Nocturne Op. 9 No. 2*, and an amateur iPhone recording of *Clair de Lune*): **7/7 exact key signatures**, **7/7 valid MusicXML 3.1**, `0.28–0.98 s/piece`.

---

## Architecture (`6.54M` Total Parameters)

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Notes + Sustain Pedals"] --> B["Model 1: Beat Tracker (4.28M)<br/>Local 50 Hz (30.7 s, 208-ch)<br/>+ Global 1.56 Hz (122.9 s, 48-ch)<br/>Cross-Attention RoPE Transformer"]
    B --> C["Rust Semi-Markov Reconciler<br/>(PyO3 + C ABI v2, 6.4 ms / 5 min)<br/>Multi-Metre Viterbi + User Locks"]
    C --> D["Model 2: Note Refiner (2.26M)<br/>512-Note BeatGridV2 Windows<br/>5-Layer RoPE Transformer<br/>Onset · Dur · Staff · Voice"]
    D --> E["Temperley Key + Meredith ps13<br/>→ Validated MusicXML 3.1"]
```

- **Model 1 — `SymbolicBeatTrackerNNX` (`4,281,041` params):** Two-scale architecture combining a `30.72 s` (`1536 × 208` @ `50 Hz`) local piano-roll + musical-rhythm encoder with a centered `122.88 s` (`192 × 48` @ `1.56 Hz`) global phrase branch injected via Core ML–safe cross-attention at layers 3 and 6. Trained with **Muon** + real `(n)ASAP` rubato transfer, randomized pedals, monotonic `tanh` hesitation warps, and human execution imperfections (note dropout, hand asynchrony, stray brushed notes).
- **Shared Rust Semi-Markov Reconciler (`scorer/rust_reconciler/`):** Candidate-thinned DP over `(IBI, grouping, beat_in_bar, fermata)` with interior-edge beat-phase scoring, penalized bar-phase resync, soft piece-level grouping pooling, and full interactive override locks (`scorer_reconcile_v2` C ABI).
- **Model 2 — `NoteRefinerNNX` (`2,260,760` params):** `512`-note `BeatGridV2`-conditioned RoPE Transformer predicting quantized onset offset (`27` classes), written duration (`24` classes + continuous `log2` regression — separating notated value from sustain-pedal extension), LH/RH staff, and multi-positive within-staff voice affinity.

---

## Pre-trained Models (`v0.0.1`)

Download `MidiToScore_v0.0.1.tgz` (~50 MB) from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases) and unpack it in the repo root:

```bash
tar -xzf MidiToScore_v0.0.1.tgz
```

This creates:
- `checkpoints/model1_beat_tracker.pkl` — Flax NNX Model 1 v5 weights + calibrated reconciler config (`4.28M` params)
- `checkpoints/model2_note_refiner.pkl` — Flax NNX Model 2 v3 weights (`2.26M` params)
- `stablehlo/model1_beat_tracker.mlir` — Portable FP32 StableHLO graph (`0 while/gather/scatter/custom_call`)
- `stablehlo/model2_note_refiner.mlir` — Portable FP32 StableHLO graph (`0 while/gather/scatter/custom_call`)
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
# Standard MIDI file (key-held note offsets)
python score_midi.py input.mid --output output.musicxml --validate

# MIDI produced by audio-to-midi v0.4.0 (sustain-extended sounding offsets)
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
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output-dir ./stablehlo
```

#### Exported Model Tensor Signatures

| Model | Inputs (`float32`) | Outputs (`float32`, exact graph order) |
|---|---|---|
| **Model 1 (`model1_beat_tracker`)** | `x (1, 1536, 208)`, `valid_mask (1, 1536)`, `x_global (1, 192, 48)`, `global_mask (1, 192)` | `event_logits (1, 1536, 3)`, `grouping_logits (1, 384, 10)`, `ibi_logits (1, 1536, 49)`, `phase_sc (1, 1536, 2)`, `subframe (1, 1536)`, `ts_change_logits (1, 384)`, `written_ts_logits (1, 384, 15)` |
| **Model 2 (`model2_note_refiner`)** | `x (1, 512, 64)`, `valid_mask (1, 512)` | `duration_log_q (1, 512)`, `duration_logits (1, 512, 24)`, `onset_logits (1, 512, 27)`, `staff_logits (1, 512, 2)`, `voice_logits (1, 512, 34)` |

### Rust Reconciler C ABI (Swift / iOS)

`scorer/rust_reconciler/src/ffi.rs` exports `scorer_reconcile_v2` via `extern "C"` for building an iOS static library / `xcframework` (`aarch64-apple-ios`) with zero Python runtime dependency. Run Rust unit tests with:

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
- **`v0.0.1` Prototype Weights:** Trained on a blend of work-disjoint [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0) and anti-leakage-filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0). Because `(n)ASAP` is non-commercial, the `v0.0.1` prototype weights are intended for research & prototyping only; commercial distribution should retrain on PDMX-only + synthetic rubato.
