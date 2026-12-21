# Midi-to-Score

**Midi-to-Score (`v1.0.0` / `FINAL_W7`)** is a **52.92M-parameter** factored neural symbolic piano sheet-music scorer in [JAX](https://github.com/jax-ml/jax) & [Flax NNX](https://flax.readthedocs.io/), paired with a unified **Rust scoring engine & C ABI workspace** (`crates/`, exposed to Python via `scorer._native` and to Swift/iOS 18 via `crates/score-ffi` + `ios/MidiToScore/`). Given solo-piano MIDI notes and sustain pedals — either clean MIDI or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) (`v0.5.0` `--finger-release` or acoustic `v0.4.0` / `v0.5.0`) — it jointly infers expressive beats, downbeats, multi-metre time signatures, quantized note onsets/durations (undoing sustain-pedal extension), grand-staff LH/RH assignment, within-staff voices, mid-piece **key-signature changes**, **section tempo changes**, **per-staff clef changes** (`G2 ↔ F4`), **pickup measures**, and audio-sync-preserving **silence trimming**, exporting MusicXML 3.1 validated against the MusicXML 3.1 DTD.

All **8 neural graphs** export to clean, static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) ready for on-device **Core ML / Apple Neural Engine** conversion (including an **iOS 18 multifunction** `MidiToScore_BeatTrackerLong.mlpackage` bundling all four `XS/S/M/L` whole-piece buckets and strictly **FP32** `MidiToScore_BeatMetre.mlpackage`), while the Rust reconciler solves a full piece in milliseconds and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas, and notation-only key/clef locks) for iOS/iPadOS sheet editing.

> **Scope & Status (`v1.0.0`):** Prototype research weights trained for solo piano with strict anti-leakage splits across `(n)ASAP`, `PERiScoPe`, `ATEPP`, `Vienna 4x22`, and anti-leakage-filtered `PDMX` scores (including expressive rubato, `audio-to-midi v0.5.0 --finger-release`, sustain-extended acoustic transcriptions, and synthetic pretraining).

---

## Benchmarks (`v1.0.0` — `NativeSession` Parity Verified)

Evaluated via the production Rust `NativeSession` pipeline (`topk_rerank=1`, `use_rust=True`, `require_native_session=True`, `blend_v13_weight=0.40`, `w_nom1=0.35`):

### Beat & Metre — `CAL143` (`51` works / `143` items)

| Metric | `v1.0.0` (`NativeSession`) | Research `FINAL_W7` Ref |
|---|---:|---:|
| **Beat CMLt** (`work_CMLt`) | **77.31%** | 77.34% |
| **Beat AMLt** (`work_AMLt`) | **86.92%** | 86.95% |
| **Beat F1** (`work_BF1`, ±70 ms) | **89.09%** | 89.10% |
| **Works ≥ 90% Beat F1** | **31 / 51** (60.8%) | 31 / 51 (60.8%) |
| **Works ≥ 70% Beat F1** | **38 / 51** (74.5%) | 38 / 51 (74.5%) |
| **Metre Composite (`work_M`, `min_dwell=6`)** | **78.04%** | 76.36% (`min_dwell=2` research ref) |
| **Downbeat F1 / Grouping / Written-TS** | **80.47% / 80.25% / 73.35%** | 79.96% / 78.31% / 70.49% |
| — *Slow / Mid / Fast / High-Rubato Beat F1* | **84.86% / 92.20% / 86.97% / 84.10%** | 84.89% / 92.20% / 86.97% / 84.10% |

### End-to-End Rhythm — `internal_dev` (`24` works / `247` items, read-only)

| Metric (`work_mean`) | **`audio_v050_fr`** (`84` items) | **`clean_midi`** (`163` items) |
|---|---:|---:|
| **`S_rhythm_barlen_equiv`** (vs ref) | **72.44%** (`72.44%` ref) | **72.77%** (`72.48%` ref) |
| **`S_rhythm_barlen_strict`** | **59.67%** | **60.15%** |
| **`S_rhythm_equiv` / `S_rhythm`** | **65.84% / 54.16%** | **65.74% / 54.26%** |
| **Beat F1 / CMLt** | **81.05% / 63.15%** | **80.62% / 63.02%** |
| **Metre `M` / DB F1 / Grp / WTS** | **57.66% / 64.71% / 55.48% / 49.43%** | **58.43% / 64.63% / 56.88% / 50.68%** |
| **Onset / Duration / Metre `F_equiv`** | **54.23% / 80.97% / 68.07%** | **53.55% / 81.21% / 69.00%** |

> *Historical note:* The `v0.4.0` baseline (`6.17M` params) scored `87.0%` Beat F1 / `74.9%` CMLt / `76.0%` AMLt / `73.1%` DB F1 on the 120-piece `(n)ASAP` split.

---

## Architecture (`52.92M` Total Parameters Across 8 Static StableHLO Graphs)

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Silence Trim (0.35 s pre-roll)<br/>Preserves Pickups + Audio Sync"] --> B1["Model 1 Long: W7-3c1 (20.91M)<br/>Whole-Piece XS/S/M/L (YaRN RoPE)<br/>290-ch Frames + Event Clusters"]
    A --> B2["Model 1 v13: Dual-Domain (26.06M)<br/>1536×290 Local + 192×70 Global<br/>+ 512×48 Event Cross-Attention"]
    B1 --> C["Log-Domain Blend (w_v13 = 0.40)<br/>+ 55-bin Auto-Slow (tail > 0.40)<br/>Unified Rust Semi-Markov Reconciler"]
    B2 --> C
    C --> D["BeatMetre Ensemble ENS_v9b_eq (4.73M, FP32)<br/>3× Equal-Weight 138-ch Rich Conv+RoPE<br/>full + w_nom1=0.35 blend → Phase-Resync DP"]
    D --> E["Two-Pass Note Refiner v080_soup (1.22M)<br/>Pass 1 (0.52M): Onset · Staff · Scale (+QPB Repair)<br/>Pass 2 (0.70M): 102-ch Dur · Voice Pointer · Ottava · PS13"]
    E --> F["Deterministic Engraving Layer<br/>Mid-Piece Key / Tempo / Clef / Ottava DP<br/>→ Validated MusicXML 3.1"]
```

- **Model 1 Long — `LongHorizonM1V14v2` (`20,911,416` params, `W7-3c1`):** Whole-piece long-horizon frame+event-cluster transformer with YaRN RoPE extrapolation across 4 static buckets (`XS: 3072×290 / 1024 ev`, `S: 6144×290 / 1536 ev`, `M: 12288×290 / 3072 ev`, `L: 20480×290 / 4096 ev`) and `55`-bin IBI head; exported using Python-unrolled chunked-Q SDPA (`q_chunk=512`) and FP32 guards for clean static StableHLO (`162–170 MB` per bucket).
- **Model 1 Short — `DualDomainBeatTrackerNNXV13` (`26,056,312` params, `M1_v13`):** 7-input dual-domain transformer (`1536×290` local + `192×70` global + `512×48` event clusters, `55`-bin IBI), blended in log-domain (`long_blend_weight=0.40`) with `W7-3c1` before a single post-blend `event_bias=[0.0, 0.4, 0.2]` calibration.
- **Unified Rust Workspace (`crates/`):** Modular Rust workspace (`score-domain`, `score-features`, `score-rhythm`, `score-decode`, `score-engraving`, `score-engine`, `score-baseline`, `score-python`, and Python-free `crates/score-ffi`) implementing `290`-ch / `70`-ch / event-cluster / `138`-ch rich BeatMetre features, `55`-bin `auto_slow` virtual-time (`0.5×`) reconciliation, candidate-thinned semi-Markov DP (`anchor_tempo=True`, `missed_beat_weight=0.50`, `phase_weight=0.80`), phase-resync BeatMetre DP (`bar_phase_resync_cost=28.0`, `min_dwell_bars=6`), guarded `QpbScaleRepair`, `UserOverrideLock` + `NotationLock`, Model 2 decoders, deterministic MusicXML 3.1 engraving, and resumable `NativeSession` scheduling.
- **Global Metre — `BeatMetreEnsembleNNX` (`4,732,576` params, `ENS_v9b_eq`, strictly FP32):** Equal-weight 3-member ensemble (`bm_v9b_conv + bm_v7c_conv + bm_v7_rich`) over `138`-ch rich beat-synchronous features (`max_beats=1024` with Hann stitching for longer pieces), blended with `w_nom1=0.35` (`full` + `nom1` passes) inside `NativeSession`.
- **Two-Pass Model 2 — `TwoPassNoteRefinerNNX` (`517,282 + 704,755 = 1,222,037` params, `model2_v080_soup_a050`):**
  - **Pass 1:** 3-layer RoPE Transformer `[1, 512, 64]` → quantized onset (`29` classes), LH/RH staff (`2`), and written scale (`3`, driving guarded `QpbScaleRepair`).
  - **Pass 2:** 4-layer RoPE Transformer `[1, 512, 102]` → `duration_log_q`, written duration (`25`), full-window causal voice pointer (`514`), neural spelling (`7`), and ottava logits (`3`).
- **Deterministic Engraving:** Mid-piece key-signature changes (`estimate_key_segments`), section tempo changes (`estimate_tempo_segments`), per-staff clef changes (`estimate_clef_segments`), `8va/8vb` ottava brackets, and silence trimming preserving pickups & audio sync.

---

## Pre-trained Models (`v1.0.0`)

Download the release assets from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases):

1. **`MidiToScore_v1.0.0_checkpoints.tgz`** — Python/JAX inference checkpoints (`checkpoints/model1_long_beat_tracker.pkl`, `checkpoints/model1_beat_tracker.pkl`, `checkpoints/beat_metre_transformer.pkl`, `checkpoints/model2_note_refiner.pkl`), `runtime_config.json`, `MANIFEST.json`, and `SHA256SUMS`.
2. **`MidiToScore_v1.0.0_stablehlo.tgz`** — Portable static FP32 StableHLO graphs (`stablehlo/*.mlir`, 8 files, `0 while/gather/scatter/custom_call`), `stablehlo/runtime_config.json`, `stablehlo/MANIFEST.json`, and `SHA256SUMS`.

```bash
tar -xzf MidiToScore_v1.0.0_checkpoints.tgz
tar -xzf MidiToScore_v1.0.0_stablehlo.tgz
```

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

# Explicit checkpoint overrides (auto-loads checkpoints/model1_long_beat_tracker.pkl for 290-ch v13)
python score_midi.py input.mid \
  --model1-long-ckpt checkpoints/model1_long_beat_tracker.pkl \
  --model1-ckpt checkpoints/model1_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output output.musicxml --validate

# MIDI produced by audio-to-midi acoustic mode (sustain-extended sounding offsets)
python score_midi.py transcribed.mid --sustain-extended --output output.musicxml
```

### Core ML Export (iOS 18 Multifunction / Apple Neural Engine)

On Linux or macOS, validate `runtime_config.json` and all 8 StableHLO `@main` signatures:

```bash
python convert_coreml.py --mlir-dir ./stablehlo --validate-only
```

On macOS (with `coremltools` and `stablehlo-coreml` installed), convert the unpacked StableHLO `.mlir` graphs directly to Core ML `.mlpackage` bundles (emits iOS 18 multifunction `MidiToScore_BeatTrackerLong.mlpackage` by default, selective FP32 ops on Model 1 (including everything that computes frame, beat and event positions), and strictly FP32 `MidiToScore_BeatMetre.mlpackage`):

```bash
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models
# Or emit standalone per-bucket Model 1 Long packages:
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models --no-multifunction
```

Model 1 positions must stay FP32: rounded to FP16, the arguments of the rotary and event-time sinusoids become too coarse as pieces get longer. Measured on the GPU against JAX, on up to 6 minutes of music:

| Package | Music | Same beat interval as JAX, FP16 → FP32 positions | Largest logit error, FP16 → FP32 positions |
| :--- | :--- | :--- | :--- |
| Long `XS` | 0.3 min | 99.3% → 100% of frames | 0.13 → 0.012 |
| Long `S` | 1.2 min | 96.8% → 99.97% | 0.91 → 0.012 |
| Long `M` | 3.4 min | 66.4% → 99.95% | 7.0 → 0.014 |
| Long `L` | 5.7 min | 59.8% → 99.91% | 7.0 → 0.019 |
| Short (windowed) | all of the above | 99.75% → 99.86% | 0.066 → 0.030 |

The multifunction package grows from 291 MB to 319 MB. (One synthetic piece per long bucket.)

Or re-export directly from the JAX checkpoints (also supports standalone `DualDomainM1V13` without `--model1-long-ckpt`):

```bash
JAX_PLATFORMS=cpu python -m scorer.m2.export_nnx \
  --model1-long-ckpt checkpoints/model1_long_beat_tracker.pkl \
  --model1-ckpt checkpoints/model1_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output-dir ./stablehlo
```

#### Exported Model Tensor Signatures (`v1.0.0`, `schema_version=2`)

| Model Key | Core ML Package / Precision | Inputs (`float32`) | Outputs (`float32`, exact graph order) |
|---|---|---|---|
| **`model1_long_beat_tracker:XS`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `XS` (`fp16`, FP32 positions) | `x (1, 3072, 290)`, `valid_mask (1, 3072)`, `ev_feats (1, 1024, 48)`, `ev_times (1, 1024)`, `ev_mask (1, 1024)` | `event_logits (1, 3072, 3)`, `grouping_logits (1, 1536, 10)`, `ibi_logits (1, 3072, 55)`, `phase_sc (1, 3072, 2)`, `subbeat_logits (1, 3072)`, `subframe (1, 3072)`, `ts_change_logits (1, 1536)`, `written_ts_logits (1, 1536, 18)` |
| **`model1_long_beat_tracker:S`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `S` (`fp16`, FP32 positions) | `x (1, 6144, 290)`, `valid_mask (1, 6144)`, `ev_feats (1, 1536, 48)`, `ev_times (1, 1536)`, `ev_mask (1, 1536)` | same 8 heads at `T=6144` / `T/2=3072` |
| **`model1_long_beat_tracker:M`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `M` (`fp16`, FP32 positions) | `x (1, 12288, 290)`, `valid_mask (1, 12288)`, `ev_feats (1, 3072, 48)`, `ev_times (1, 3072)`, `ev_mask (1, 3072)` | same 8 heads at `T=12288` / `T/2=6144` |
| **`model1_long_beat_tracker:L`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `L` (`fp16`, FP32 positions) | `x (1, 20480, 290)`, `valid_mask (1, 20480)`, `ev_feats (1, 4096, 48)`, `ev_times (1, 4096)`, `ev_mask (1, 4096)` | same 8 heads at `T=20480` / `T/2=10240` |
| **`model1_beat_tracker`** | `MidiToScore_BeatTracker.mlpackage` (`fp16`, FP32 positions) | `x (1, 1536, 290)`, `valid_mask (1, 1536)`, `x_global (1, 192, 70)`, `global_mask (1, 192)`, `ev_feats (1, 512, 48)`, `ev_times (1, 512)`, `ev_mask (1, 512)` | same 8 heads at `T=1536` / `T/2=768` |
| **`beat_metre_transformer`** | `MidiToScore_BeatMetre.mlpackage` (**strict `fp32`**, off-ANE) | `x_beats (1, 1024, 138)`, `valid_mask (1, 1024)` | `downbeat_logits (1, 1024)`, `grouping_logits (1, 1024, 10)`, `octave_logits (1, 1024, 3)`, `written_ts_logits (1, 1024, 18)` |
| **`model2_pass1`** | `MidiToScore_NoteRefinerPass1.mlpackage` (`fp16`) | `x (1, 512, 64)`, `valid_mask (1, 512)` | `onset_logits (1, 512, 29)`, `scale_logits (1, 3)`, `staff_logits (1, 512, 2)` |
| **`model2_pass2`** | `MidiToScore_NoteRefinerPass2.mlpackage` (`fp16`) | `x (1, 512, 102)`, `valid_mask (1, 512)` | `duration_log_q (1, 512)`, `duration_logits (1, 512, 25)`, `spelling_logits (1, 512, 7)`, `voice_logits (1, 512, 514)`, `ottava_logits (1, 512, 3)` |

### Unified Rust C ABI & iOS 18 Swift Package (`crates/score-ffi` & `ios/MidiToScore`)

- `crates/score-ffi/` exports a Python-free opaque-handle C ABI v1 (`crates/score-ffi/include/midi_to_score.h`) driving `score-engine` (`MTS_MODEL_MODEL1_LONG == 5`, `mts_engine_create`, `mts_session_from_events`, `mts_session_next` / `mts_session_submit`, `mts_session_take_result`, `mts_result_musicxml`, zero-model `mts_result_re_engrave_musicxml` and `mts_result_engrave`, per-range metre evidence `mts_result_metre_evidence_json`, and refcounted `MTS_Buffer` tensor leasing).
- `ios/MidiToScore/` provides the Swift 6 / iOS 18+ (`Core ML` + `SwiftPM`) wrapper (`MidiToScore`, `SessionRunner`, `CoreMLRunner`, `ScoreResult`, and `CMidiToScore`), including multifunction bucket loading with standalone fallback and clamping FP32/BeatMetre models off the Neural Engine to `.cpuAndGPU`. On macOS with Xcode and Apple Rust targets installed:

```bash
./scripts/build_xcframework.sh
```

Run workspace tests, strict C11 smoke test, and the Python test suite:

```bash
cargo test --workspace --release
cc -std=c11 -Wall -Wextra -Werror -I crates/score-ffi/include crates/score-ffi/tests/c_abi_smoke.c target/release/libscore_ffi.so -Wl,-rpath,target/release -lpthread -ldl -lm -o /tmp/mts_c_abi_smoke && /tmp/mts_c_abi_smoke && rm -f /tmp/mts_c_abi_smoke
JAX_PLATFORMS=cpu python -m pytest -v scorer/tests/ scorer/m2/tests/
```

---

## License & Dataset Provenance

- **Code:** Licensed under the [MIT License](LICENSE).
- **`v1.0.0` Prototype Weights:** Trained on strictly anti-leakage-verified splits across [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0), [PERiScoPe v1.1](https://github.com/CPJKU/periscope) (non-commercial research), [ATEPP v1.2](https://github.com/Boren-Xue/ATEPP) (CC BY 4.0), [Vienna 4x22](https://github.com/CPJKU/vienna4x22) (CC BY 4.0), and anti-leakage-filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0). Because `(n)ASAP` and `PERiScoPe` are non-commercial, the `v1.0.0` prototype weights are intended for research & prototyping only; commercial distribution requires retraining solely on CC-BY corpora.
