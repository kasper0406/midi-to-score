# Midi-to-Score

**Midi-to-Score (`v1.1.0` / `V1_1_SMALL_M1_LONG`)** is an **11.57M-parameter** factored neural symbolic piano sheet-music scorer in [JAX](https://github.com/jax-ml/jax) & [Flax NNX](https://flax.readthedocs.io/) (**4.57× smaller** than `v1.0.0`'s `52.92M`), paired with a unified **Rust scoring engine & C ABI workspace** (`crates/`, exposed to Python via `scorer._native` and to Swift/iOS 18 via `crates/score-ffi` + `ios/MidiToScore/`). It replaces `v1.0.0`'s two-model `46.97M` Model 1 stack (`W7-3c1` + `M1_v13`) with a single compact, multi-genre **`5.62M` (`5.766 MiB` selective-blocks INT8)** standalone `LongHorizonM1V14v2` (`small`) model + `bs2_cap8000` reconciler, alongside the unchanged `4.73M` FP32 `BeatMetre` (`ENS_v9b_eq`) and `1.22M` two-pass `Model 2` (`model2_v080_soup_a050`).

Given solo-piano MIDI notes and sustain pedals — either clean MIDI or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) (`v0.5.0` `--finger-release` or acoustic `v0.4.0` / `v0.5.0`) — it jointly infers expressive beats, downbeats, multi-metre time signatures, quantized note onsets/durations (undoing sustain-pedal extension), grand-staff LH/RH assignment, within-staff voices, mid-piece **key-signature changes**, **section tempo changes**, **per-staff clef changes** (`G2 ↔ F4`), **pickup measures**, and audio-sync-preserving **silence trimming**, exporting MusicXML 3.1 validated against the MusicXML 3.1 DTD.

All **7 neural graphs** export to clean, static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) ready for on-device **Core ML / Apple Neural Engine** conversion (with default per-channel symmetric **INT8 weight-only quantization** on Model 1 & Model 2, iOS 18 multifunction `MidiToScore_BeatTrackerLong.mlpackage` bundling all four `XS/S/M/L` whole-piece buckets with `weight.bin` deduplication checks, and strictly **FP32** `MidiToScore_BeatMetre.mlpackage`), while the Rust reconciler solves a full piece in milliseconds and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas, and notation-only key/clef locks) for iOS/iPadOS sheet editing.

> **Scope & Status (`v1.1.0`):** Prototype research weights trained for solo piano across classical, pop, and jazz corpora with strict anti-leakage splits (`(n)ASAP`, `PERiScoPe`, `ATEPP`, `Vienna 4x22`, `PDMX`, `MAESTRO v3`, `POP909`, `JTD v0.2`, and `Gangqinpu`). Backward compatibility with `v1.0.0` (`default_runtime_config_v1_json`) and `v0.5.0` (`default_runtime_config_json`) configs and C ABI v1 (`MTS_ABI_VERSION == 1`) is preserved.

---

## Benchmarks (`v1.1.0`)

Sealed holdouts (`CAL143`, `internal_dev`, and `NBM-DEV`) were kept **intentionally untouched** during `v1.1.0` development so they remain clean for upcoming post-`v1.1.0` iteration. All `v1.1.0` metrics below were evaluated strictly on leak-cleaned dev sets (`carve80`, `POP909 dev`, `JTD dev_strict`, `GQP val`).

### End-to-End `NativeSession` Beat & BeatMetre (`ENS_v9b_eq`, strict FP32)

Evaluated via the production Rust `NativeSession` pipeline (`model1=None`, standalone `soup3_clean_final_v3.pkl`, `bs2_cap8000` reconciler, `w_nom1=0.35`, `topk_rerank=1`, `use_rust=True`, `require_native_session=True`):

| Clean Dev Set | Aggregation | **Beat CMLt** | **Beat AMLt** | **Beat F1** | **DB F1** | **Primary TS** | **BPB Exact** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`carve80` (no BeatMetre)** (`909` / `80` grp) | work-macro (80g) | **60.65%** | **70.76%** | **79.08%** | 58.85% | 49.99% | 53.36% |
| **`carve80` (+ `ENS_v9b_eq`)** (`909` / `80` grp) | work-macro (80g) | **60.65%** | **70.76%** | **79.08%** | **65.13%** (+6.28) | **74.47%** (+24.48) | **76.76%** (+23.40) |
| **`POP909 dev`** (`90` / `33` grp) | item-mean | **75.87%** | **94.87%** | **89.71%** | **69.67%** | — *(meta is `bpb,qpb`)* | **91.11%** |
| **`JTD dev_strict`** (`84` / `3` grp) | item-mean | **79.09%** | **80.23%** | **86.54%** | 34.17% *(auto DB)* | 51.19% | 54.76% |
| **`GQP val`** (`390` / `336` grp) | item-mean | **77.86%** | **89.53%** | **89.30%** | **84.90%** | **82.31%** | **84.62%** |

> *Parity note:* On `carve80` (`no_bm`), `NativeSession`'s live Rust `float32` `290`-ch encoder gives `60.65%` work-macro (`56.09%` item-mean, `70.76%` AMLt) vs `61.66%` (`56.18%` item-mean, `70.74%` AMLt) with pre-cached `float16`-compressed `284`-ch features below — the entire difference stems from one volatile `n=1` coin-flip piece (*Amy Beach, Eskimos Op. 64 No. 2*) flipping octave (`67.84% -> 1.17%`, `-0.83 pp` of 80 groups); `POP909`, `JTD`, and `GQP` match within `0.01–0.11 pp`.

### Selective-Blocks INT8 (`5.766 MiB`) vs FP32 & `medium` Baseline (`12.20 MiB`)

Measured using the 3-seed uniform weight soup `soup3_clean_final_v3.pkl` (`5,619,184` params, shared `small_v25_s1/seed_42` basin):

| Model / Decoder | M1 INT8 Size | `carve80` g80 | `Δ INT8` | Max Grp Drop | `POP909` | `JTD` | `GQP` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `medium` soup baseline (`c0_bs4_cap2500`, INT8) | `12.20 MiB` | `59.57%` | `+0.07 pp` | `-0.87 pp` | — | — | — |
| **`v1.1.0` `small` soup (`c0_bs4_cap2500`, INT8)** | **`5.766 MiB`** | **`61.30%`** (`+1.73 pp`) | `-0.01 pp` | `-0.81 pp` | `75.81%` | `74.69%` | `77.84%` |
| **`v1.1.0` `small` soup (`bs2_cap8000`, FP32)** | *(FP32 ref)* | `61.66%` | — | — | `75.85%` | `78.99%` | `77.85%` |
| **`v1.1.0` `small` soup (`bs2_cap8000`, INT8)** | **`5.766 MiB`** | **`61.67%`** | **`+0.01 pp`** | **`-1.14 pp`** | **`75.87%`** | **`79.03%`** | **`77.87%`** |

*(All 3-genre standalone `score_midi.py --validate` MusicXML 3.1 DTD smoke tests also pass `valid=True`: classical `GQP` `1,438` notes, pop `POP909 #448` `1,774` notes, and jazz `JTD Wynton Kelly` `4,643` notes.)*

### Historical Reference (`v1.0.0` `52.92M` — `CAL143` & `internal_dev`)

Previously verified on `v1.0.0` (`W7-3c1` + `0.40 * M1_v13` + `ENS_v9b_eq` + `model2_v080_soup_a050`; **not** re-run for `v1.1.0` to keep holdouts sealed):

| Split | Metrics (`v1.0.0` `NativeSession`) |
|---|---|
| **`CAL143`** (`51` works / `143` items) | Beat CMLt **77.31%** · AMLt **86.92%** · Beat F1 **89.09%** · Metre `M` **78.04%** · DB F1 **80.47%** · Grp **80.25%** · WTS **73.35%** |
| **`internal_dev`** (`24` works / `247` items) | `audio_v050_fr` `S_rhythm_barlen_equiv` **72.44%** (Beat F1 **81.05%**, CMLt **63.15%**) · `clean_midi` **72.77%** (Beat F1 **80.62%**, CMLt **63.02%**) |

> *Earlier note:* The `v0.4.0` baseline (`6.17M` params) scored `87.0%` Beat F1 / `74.9%` CMLt / `76.0%` AMLt / `73.1%` DB F1 on the 120-piece `(n)ASAP` split.

---

## Architecture (`11.57M` Total Parameters Across 7 Static StableHLO Graphs)

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Silence Trim (0.35 s pre-roll)<br/>Preserves Pickups + Audio Sync"] --> B["Model 1 Long: small (5.62M)<br/>Standalone Whole-Piece XS/S/M/L (YaRN RoPE)<br/>290-ch Frames + Event Clusters"]
    B --> C["55-bin Auto-Slow (tail > 0.40)<br/>bs2_cap8000 Semi-Markov Reconciler<br/>Unified Rust Engine"]
    C --> D["BeatMetre Ensemble ENS_v9b_eq (4.73M, FP32)<br/>3× Equal-Weight 138-ch Rich Conv+RoPE<br/>full + w_nom1=0.35 blend → Phase-Resync DP"]
    D --> E["Two-Pass Note Refiner v080_soup (1.22M)<br/>Pass 1 (0.52M): Onset · Staff · Scale (+QPB Repair)<br/>Pass 2 (0.70M): 102-ch Dur · Voice Pointer · Ottava · PS13"]
    E --> F["Deterministic Engraving Layer<br/>Mid-Piece Key / Tempo / Clef / Ottava DP<br/>→ Validated MusicXML 3.1"]
```

- **Model 1 Long — `LongHorizonM1V14v2` (`small`, `5,619,184` params, `soup3_clean_final_v3.pkl`):** Standalone whole-piece frame+event-cluster transformer (`d_model=192`, `num_heads=6`, `num_layers=8`, `skip_dim=64`, `event_layers=3`, YaRN RoPE) across 4 static buckets (`XS: 3072×290 / 1024 ev`, `S: 6144×290 / 1536 ev`, `M: 12288×290 / 3072 ev`, `L: 20480×290 / 4096 ev`) and `55`-bin IBI head. Replaces both `W7-3c1` (`20.91M`) and `M1_v13` (`26.06M`) with a single `5.62M` model (`45–52 MB` FP32 StableHLO per bucket; `5.766 MiB` selective-blocks INT8).
- **Unified Rust Workspace (`crates/`):** Modular Rust workspace (`score-domain`, `score-features`, `score-rhythm`, `score-decode`, `score-engraving`, `score-engine`, `score-baseline`, `score-python`, and Python-free `crates/score-ffi`) supporting `RuntimeConfig::v1_1_0_default()` (`long_blend_weight=0.0`, `candidate_block_size=2`, `max_candidates_per_5min=8000`, skipping `Model1V13` directly after `Model1Long`), while preserving `v1_0_0_default()` and `default()` (`v0.5.0`).
- **Global Metre — `BeatMetreEnsembleNNX` (`4,732,576` params, `ENS_v9b_eq`, strictly FP32):** Equal-weight 3-member ensemble (`bm_v9b_conv + bm_v7c_conv + bm_v7_rich`) over `138`-ch rich beat-synchronous features (`max_beats=1024` with Hann stitching for longer pieces), blended with `w_nom1=0.35` (`full` + `nom1` passes) inside `NativeSession`.
- **Two-Pass Model 2 — `TwoPassNoteRefinerNNX` (`517,282 + 704,755 = 1,222,037` params, `model2_v080_soup_a050`):**
  - **Pass 1:** 3-layer RoPE Transformer `[1, 512, 64]` → quantized onset (`29` classes), LH/RH staff (`2`), and written scale (`3`, driving guarded `QpbScaleRepair`).
  - **Pass 2:** 4-layer RoPE Transformer `[1, 512, 102]` → `duration_log_q`, written duration (`25`), full-window causal voice pointer (`514`), neural spelling (`7`), and ottava logits (`3`).
- **Deterministic Engraving:** Mid-piece key-signature changes (`estimate_key_segments`), section tempo changes (`estimate_tempo_segments`), per-staff clef changes (`estimate_clef_segments`), `8va/8vb` ottava brackets, and silence trimming preserving pickups & audio sync.

---

## Pre-trained Models (`v1.1.0`)

Download the release assets from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases):

1. **`MidiToScore_v1.1.0_checkpoints.tgz`** (`~41 MB`, down from `196 MB` in `v1.0.0`) — Python/JAX inference checkpoints (`checkpoints/model1_long_beat_tracker.pkl`, `checkpoints/beat_metre_transformer.pkl`, `checkpoints/model2_note_refiner.pkl`), `runtime_config.json`, `MANIFEST.json`, and `SHA256SUMS`.
2. **`MidiToScore_v1.1.0_stablehlo.tgz`** (`~122 MB`, down from `506 MB` in `v1.0.0`) — Portable static FP32 StableHLO graphs (`stablehlo/*.mlir`, 7 files, `0 while/gather/scatter/custom_call`), `stablehlo/runtime_config.json`, `stablehlo/MANIFEST.json`, and `SHA256SUMS`.

```bash
tar -xzf MidiToScore_v1.1.0_checkpoints.tgz
tar -xzf MidiToScore_v1.1.0_stablehlo.tgz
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
# Auto-detects standalone v1.1.0 (`checkpoints/model1_long_beat_tracker.pkl`) or v1.0.0 blend pair
python score_midi.py input.mid --output output.musicxml --validate

# Explicit standalone v1.1.0 checkpoint overrides
python score_midi.py input.mid \
  --model1-long-ckpt checkpoints/model1_long_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output output.musicxml --validate

# MIDI produced by audio-to-midi acoustic mode (sustain-extended sounding offsets)
python score_midi.py transcribed.mid --sustain-extended --output output.musicxml
```

### Core ML Export (iOS 18 Multifunction / INT8 Weight Compression)

On Linux or macOS, validate `runtime_config.json` and all 7 StableHLO `@main` signatures:

```bash
python convert_coreml.py --mlir-dir ./stablehlo --validate-only
```

On macOS (with `coremltools` and `stablehlo-coreml` installed), convert the unpacked StableHLO `.mlir` graphs directly to Core ML `.mlpackage` bundles. By default (`--weight-quantize int8`), `convert_coreml.py` applies per-channel symmetric INT8 weight-only quantization scoped strictly to `linear`/`conv`/`conv_transpose`/`matmul` weights (`global_config=None`, preserving YaRN RoPE/mask constants and selective FP32 ops including everything that computes frame, beat, and event positions) on `Model1Long` (and `Model1` if present) and `Model2` Pass 1/2 while keeping **`BeatMetre` strictly FP32**. Passing `--fp32` or `--weight-quantize none` disables INT8 quantization. Multifunction merging prints total `.mlpackage` and `weight.bin` MiB sizes (warning if `weight.bin > 1.5×` a single bucket):

```bash
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models
# Opt out of INT8 weight quantization (FP16/FP32 weights):
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models --weight-quantize none
# Emit standalone per-bucket Model 1 Long packages:
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models --no-multifunction
# Verify converted packages (shapes, finite outputs, optional fixture parity, and MiB sizes):
python scripts/verify_ios_coreml_parity.py --coreml-dir ./coreml_models
```

Model 1 positions must stay FP32: rounded to FP16, the arguments of the rotary and event-time sinusoids become too coarse as pieces get longer. On the `v1.0.0` Model 1 GPU check against JAX (up to 6 min of music), keeping positions FP32 moved beat-interval agreement from `59.8%` to `99.91%` on Long `L` (`max_err 7.0 -> 0.019`) and `66.4%` to `99.95%` on Long `M` (`7.0 -> 0.014`), and `convert_coreml.py` preserves that exact position guard for `v1.1.0`.

Or re-export directly from the JAX checkpoints (`--model1-ckpt` is optional when `--model1-long-ckpt` is passed):

```bash
JAX_PLATFORMS=cpu python -m scorer.m2.export_nnx \
  --model1-long-ckpt checkpoints/model1_long_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output-dir ./stablehlo
```

#### Exported Model Tensor Signatures (`v1.1.0`, `schema_version=2`)

| Model Key | Core ML Package / Precision | Inputs (`float32`) | Outputs (`float32`, exact graph order) |
|---|---|---|---|
| **`model1_long_beat_tracker:XS`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `XS` (`fp16`, FP32 positions + `int8` weights) | `x (1, 3072, 290)`, `valid_mask (1, 3072)`, `ev_feats (1, 1024, 48)`, `ev_times (1, 1024)`, `ev_mask (1, 1024)` | `event_logits (1, 3072, 3)`, `grouping_logits (1, 1536, 10)`, `ibi_logits (1, 3072, 55)`, `phase_sc (1, 3072, 2)`, `subbeat_logits (1, 3072)`, `subframe (1, 3072)`, `ts_change_logits (1, 1536)`, `written_ts_logits (1, 1536, 18)` |
| **`model1_long_beat_tracker:S`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `S` (`fp16`, FP32 positions + `int8` weights) | `x (1, 6144, 290)`, `valid_mask (1, 6144)`, `ev_feats (1, 1536, 48)`, `ev_times (1, 1536)`, `ev_mask (1, 1536)` | same 8 heads at `T=6144` / `T/2=3072` |
| **`model1_long_beat_tracker:M`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `M` (`fp16`, FP32 positions + `int8` weights) | `x (1, 12288, 290)`, `valid_mask (1, 12288)`, `ev_feats (1, 3072, 48)`, `ev_times (1, 3072)`, `ev_mask (1, 3072)` | same 8 heads at `T=12288` / `T/2=6144` |
| **`model1_long_beat_tracker:L`** | `MidiToScore_BeatTrackerLong.mlpackage` fn `L` (`fp16`, FP32 positions + `int8` weights) | `x (1, 20480, 290)`, `valid_mask (1, 20480)`, `ev_feats (1, 4096, 48)`, `ev_times (1, 4096)`, `ev_mask (1, 4096)` | same 8 heads at `T=20480` / `T/2=10240` |
| **`beat_metre_transformer`** | `MidiToScore_BeatMetre.mlpackage` (**strict `fp32`**, no quantization, off-ANE) | `x_beats (1, 1024, 138)`, `valid_mask (1, 1024)` | `downbeat_logits (1, 1024)`, `grouping_logits (1, 1024, 10)`, `octave_logits (1, 1024, 3)`, `written_ts_logits (1, 1024, 18)` |
| **`model2_pass1`** | `MidiToScore_NoteRefinerPass1.mlpackage` (`fp16` + `int8` weights) | `x (1, 512, 64)`, `valid_mask (1, 512)` | `onset_logits (1, 512, 29)`, `scale_logits (1, 3)`, `staff_logits (1, 512, 2)` |
| **`model2_pass2`** | `MidiToScore_NoteRefinerPass2.mlpackage` (`fp16` + `int8` weights) | `x (1, 512, 102)`, `valid_mask (1, 512)` | `duration_log_q (1, 512)`, `duration_logits (1, 512, 25)`, `spelling_logits (1, 512, 7)`, `voice_logits (1, 512, 514)`, `ottava_logits (1, 512, 3)` |

### Unified Rust C ABI & iOS 18 Swift Package (`crates/score-ffi` & `ios/MidiToScore`)

- `crates/score-ffi/` exports a Python-free opaque-handle C ABI v1 (`crates/score-ffi/include/midi_to_score.h`) driving `score-engine` (`MTS_MODEL_MODEL1_LONG == 5`, `mts_engine_create`, `mts_session_from_events`, `mts_session_next` / `mts_session_submit`, `mts_session_take_result`, `mts_result_musicxml`, zero-model `mts_result_re_engrave_musicxml` and `mts_result_engrave`, per-range metre evidence `mts_result_metre_evidence_json`, and refcounted `MTS_Buffer` tensor leasing).
- `ios/MidiToScore/` provides the Swift 6 / iOS 18+ (`Core ML` + `SwiftPM`) wrapper (`MidiToScore`, `SessionRunner`, `CoreMLRunner`, `ScoreResult`, and `CMidiToScore`), supporting standalone `v1.1.0` bundles (omitting `MidiToScore_BeatTracker.mlpackage` when `model1.model1_long_enabled=true` and `model1.long_blend_weight=0.0`), multifunction bucket loading with standalone fallback, and clamping FP32/BeatMetre models off the Neural Engine to `.cpuAndGPU`. On macOS with Xcode and Apple Rust targets installed:

```bash
./scripts/build_xcframework.sh
```

Run workspace tests, strict C11 smoke test (`libscore_ffi.a` staticlib), and the Python test suite:

```bash
cargo test --workspace --release
cargo build -p score-ffi --release
cc -std=c11 -Wall -Wextra -Werror -I crates/score-ffi/include crates/score-ffi/tests/c_abi_smoke.c target/release/libscore_ffi.a -lpthread -ldl -lm -o /tmp/mts_c_abi_smoke && /tmp/mts_c_abi_smoke && rm -f /tmp/mts_c_abi_smoke
JAX_PLATFORMS=cpu python -m pytest -v scorer/tests/ scorer/m2/tests/
```

---

## License & Dataset Provenance

- **Code:** Licensed under the [MIT License](LICENSE).
- **`v1.1.0` Prototype Weights:** Trained on strictly anti-leakage-verified splits across [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0), [PERiScoPe v1.1](https://github.com/CPJKU/periscope) (non-commercial research), [ATEPP v1.2](https://github.com/Boren-Xue/ATEPP) (CC BY 4.0), [Vienna 4x22](https://github.com/CPJKU/vienna4x22) (CC BY 4.0), anti-leakage-filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0), [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (CC BY-NC-SA 4.0), [POP909](https://github.com/music-x-lab/POP909-Dataset) (MIT), [Jazz Trio Database v0.2](https://github.com/HuwCheston/Jazz-Trio-Database) (CC BY 4.0), and Gangqinpu (non-commercial research). Because `(n)ASAP`, `PERiScoPe`, `MAESTRO v3`, and `Gangqinpu` include non-commercial / research-only terms, the `v1.1.0` prototype weights are intended for open-source hobby, research, and prototyping use only; commercial distribution requires retraining solely on permissively licensed corpora.
