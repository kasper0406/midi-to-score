# Midi-to-Score

**Midi-to-Score (`v1.2.0`)** converts solo-piano MIDI — clean performances or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) — into DTD-validated **MusicXML 3.1** across classical, pop, and jazz repertoire. It pairs a compact **11.57M-parameter** factored neural stack in [JAX](https://github.com/jax-ml/jax) / [Flax NNX](https://flax.readthedocs.io/) with a unified **Rust scoring engine & C ABI** (`crates/`, exposed to Python via `scorer._native` and to Swift/iOS 18 via `crates/score-ffi` + `ios/MidiToScore/`).

All **7 neural graphs** export to static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) for on-device **Core ML / Apple Neural Engine** execution, while the Rust reconciler resolves beats, bars, and multi-metre changes in milliseconds and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas, and notation-only key/clef locks) for sheet editing.

---

## Architecture & Approach

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Silence Trim (0.35 s pre-roll)<br/>Preserves Pickups + Audio Sync"] --> B["Model 1 Long: small (5.62M)<br/>Whole-Piece XS/S/M/L (YaRN RoPE)<br/>290-ch Frames + Event Clusters"]
    B --> C["55-bin Auto-Slow + bs2_cap8000<br/>Rust Semi-Markov Reconciler<br/>+ 9.5 KiB Pure-Rust Level Selector"]
    C --> D["Multigenre BeatMetre (4.73M, FP32)<br/>3-Member 138-ch Conv+RoPE Ensemble<br/>full + w_nom1=0.35 → Phase-Resync DP"]
    D --> E["Two-Pass Note Refiner (1.22M)<br/>Pass 1: Onset · Staff · Scale<br/>Pass 2: Dur · Voice Pointer · Ottava · PS13"]
    E --> F["Deterministic Engraving<br/>Mid-Piece Key / Tempo / Clef / Ottava<br/>→ Validated MusicXML 3.1"]
```

- **Factored compact stack (`11,573,797` params across 7 static graphs):** Whole-piece `LongHorizonM1V14v2` (`small`, `5.62M`, `d_model=192`, YaRN RoPE across `XS/S/M/L` buckets, `55`-bin IBI head), a 3-member `138`-ch multigenre `BeatMetreEnsembleV9b` (`4.73M`, strictly FP32), and a two-pass `TwoPassNoteRefinerNNX` (`0.52M + 0.70M = 1.22M`) predicting quantized onsets, durations, LH/RH staff, written scale, causal voice pointers, spelling, and `8va/8vb` ottava logits.
- **Mixed precision tuned for stability:** Per-channel symmetric **INT8 weight-only quantization** on Model 1 (`5.766 MiB` selective-blocks INT8) and Model 2, keeping positional math and **`BeatMetre` strictly FP32** (running off-ANE via `.cpuAndGPU`). Downbeat logits are analytically debiased (`-ln 2`) inside BeatMetre refinement (leaving the level selector invariant).
- **Pure-Rust 2-candidate Level Selector (`9.5 KiB`):** Evaluates the primary beat grid against a forced `duration_normalize=true` alternative via an embedded MLP over DP, symbolic, and BeatMetre features (`enable_dn_level_selector=true`) to resolve `2×`/`0.5×` metrical ambiguity with zero extra neural graph overhead; lazy `nom1` execution skips the losing candidate's second BeatMetre pass.
- **Deterministic engraving & interactive editing:** Mid-piece key-signature, tempo, per-staff clef (`G2 ↔ F4`), and `8va/8vb` ottava segmentation, audio-sync-preserving silence trimming, pickup measures, and zero-model re-engraving through `score-ffi`.
- **Unified runtime (`crates/` + `ios/MidiToScore/`):** Python-free C ABI v1 (`crates/score-ffi/include/midi_to_score.h`, `MTS_ABI_VERSION == 1`) and Swift 6 / iOS 18+ SwiftPM wrapper driving the same Rust engine used by Python evaluation and CLI scoring.

---

## Benchmarks — Clean Dev Set (model-selected; sealed holdouts untouched)

Evaluated end-to-end via the live Rust `NativeSession` pipeline (`enable_dn_level_selector=true`, `bs2_cap8000`, `w_nom1=0.35` with lazy `nom1`, `downbeat_logit_bias=-ln 2`, `topk_rerank=1`, strict FP32 `BeatMetre`, selective-blocks INT8 `Model 1` at **`5.766 MiB`**) across **1,473** leak-cleaned dev items (`0` errors, `0` NaN/Inf). All rows report **group-macro means** with **95% group bootstrap CIs** (`B=5,000`; item-mean in parentheses). FP32 matches INT8 within `0.00–0.22 pp` on `CMLt`.

| Clean Dev Set (Group Key) | Beat CMLt | Beat AMLt | Beat F1 | DB F1 | Primary TS | BPB Exact | Segs/Piece |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`carve80`** (`909` / `80` grp) | **61.85%** `[54.7, 69.0]` *(item 57.09%)* | **71.90%** `[66.1, 77.2]` | **79.45%** `[75.8, 83.0]` | **65.58%** `[59.9, 71.1]` | **75.51%** `[67.2, 83.3]` | **77.76%** `[70.1, 85.0]` | **1.03** *(item 1.06)* |
| **`POP909 dev`** (`90` / `33` artists) | **80.26%** `[69.4, 89.9]` *(item 77.95%)* | **91.64%** `[84.2, 96.9]` | **90.75%** `[86.1, 94.6]` | **70.18%** `[62.1, 78.0]` | — *(meta is `bpb,qpb`)* | **94.39%** `[87.1, 99.7]` | **1.00** |
| **`JTD dev_strict`** (`84` / `3` pianists) | **79.33%** `[73.9, 86.4]` *(item 79.07%)* | **80.36%** `[73.9, 89.5]` | **87.05%** `[81.9, 92.7]` | **36.51%** *(manual-27; 84-auto 44.58%)* | **97.56%** `[92.7, 100.0]` | **98.37%** `[95.1, 100.0]` | **1.00** |
| **`GQP val`** (`390` / `336` groups) | **77.61%** `[73.8, 81.3]` *(item 78.86%)* | **89.30%** `[87.3, 91.2]` | **89.04%** `[87.3, 90.7]` | **84.90%** `[82.5, 87.2]` | **82.99%** `[78.9, 87.0]` | **84.47%** `[80.5, 88.2]` | **1.01** |

> *Notes:* All 27 human-annotated JTD downbeat tracks belong to 1 pianist (`junior mance`), so `manual-27` DB F1 (`36.51%` INT8; `34.49%` FP32) is reported without a cross-pianist CI; `carve80` `104`-work clean macro is `60.56%` (`[54.0, 67.0]`). The embedded level selector skips duplicate BeatMetre passes on **75.4%** of items (`1,110 / 1,473` INT8; `2` BeatMetre calls on dedup pieces, **`3`** on non-dedup via lazy `nom1`). All 3-genre `score_midi.py --validate` MusicXML 3.1 DTD smoke tests pass (`valid=True` on classical, pop, and jazz). Dev-only manifests & loaders live in `scorer/m2/manifests/` and `scorer/m2/corpora/`; in-tree trainers live in `scorer/m2/v12/`.

---

## Pre-trained Models (`v1.2.0`)

Download from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases):

- **`MidiToScore_v1.2.0_checkpoints.tgz`** (`40.8 MiB`) — Python/JAX checkpoints (`checkpoints/*.pkl`), `runtime_config.json`, `MANIFEST.json`, and `SHA256SUMS`.
- **`MidiToScore_v1.2.0_stablehlo.tgz`** (`121.4 MiB`) — 7 static FP32 StableHLO graphs (`stablehlo/*.mlir`), `stablehlo/runtime_config.json`, `stablehlo/MANIFEST.json`, and `SHA256SUMS`.

```bash
tar -xzf MidiToScore_v1.2.0_checkpoints.tgz
tar -xzf MidiToScore_v1.2.0_stablehlo.tgz
```

---

## Setup & Usage

```bash
# Install JAX for your platform (CPU or CUDA), Python deps, and the Rust extension (`scorer._native`)
pip install jax && pip install -r requirements.txt
pip install maturin && maturin develop --release

# Score solo-piano MIDI to DTD-validated MusicXML 3.1 (auto-detects bundle metadata from runtime_config.json)
python score_midi.py input.mid --output output.musicxml --validate

# MIDI with sustain-extended note offsets (e.g. audio-to-midi acoustic mode)
python score_midi.py transcribed.mid --sustain-extended --output output.musicxml
```

### Core ML Export & iOS 18 Integration

```bash
# Validate runtime_config.json and all 7 StableHLO signatures (Linux or macOS)
python convert_coreml.py --mlir-dir ./stablehlo --validate-only

# Convert to Core ML on macOS (INT8 weights on M1/M2, FP32 positions, strict FP32 BeatMetre)
python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models
python scripts/verify_ios_coreml_parity.py --coreml-dir ./coreml_models

# Build iOS XCFramework on macOS (Swift 6 / iOS 18+ SwiftPM package in ios/MidiToScore/)
./scripts/build_xcframework.sh
```

Use `--weight-quantize none` (or `--fp32`) to disable INT8 compression, or `--no-multifunction` to emit standalone bucket packages. Model 1 positions must stay FP32 to avoid rotary/event-time sinusoid drift on long pieces, and `BeatMetre` stays strictly FP32 off-ANE. To re-export StableHLO directly from JAX checkpoints:

```bash
JAX_PLATFORMS=cpu python -m scorer.m2.export_nnx \
  --model1-long-ckpt checkpoints/model1_long_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output-dir ./stablehlo
```

| Model Key | Core ML Package / Precision | Inputs (`float32`) | Outputs (`float32`, exact order) |
|---|---|---|---|
| `model1_long_beat_tracker:XS` | `MidiToScore_BeatTrackerLong.mlpackage` fn `XS` (`fp16`, FP32 pos + `int8`) | `x (1, 3072, 290)`, `valid_mask (1, 3072)`, `ev_feats (1, 1024, 48)`, `ev_times (1, 1024)`, `ev_mask (1, 1024)` | `event_logits (1, 3072, 3)`, `grouping_logits (1, 1536, 10)`, `ibi_logits (1, 3072, 55)`, `phase_sc (1, 3072, 2)`, `subbeat_logits (1, 3072)`, `subframe (1, 3072)`, `ts_change_logits (1, 1536)`, `written_ts_logits (1, 1536, 18)` |
| `model1_long_beat_tracker:S` | `MidiToScore_BeatTrackerLong.mlpackage` fn `S` (`fp16`, FP32 pos + `int8`) | `x (1, 6144, 290)`, `valid_mask (1, 6144)`, `ev_feats (1, 1536, 48)`, `ev_times (1, 1536)`, `ev_mask (1, 1536)` | same 8 heads at `T=6144` / `T/2=3072` |
| `model1_long_beat_tracker:M` | `MidiToScore_BeatTrackerLong.mlpackage` fn `M` (`fp16`, FP32 pos + `int8`) | `x (1, 12288, 290)`, `valid_mask (1, 12288)`, `ev_feats (1, 3072, 48)`, `ev_times (1, 3072)`, `ev_mask (1, 3072)` | same 8 heads at `T=12288` / `T/2=6144` |
| `model1_long_beat_tracker:L` | `MidiToScore_BeatTrackerLong.mlpackage` fn `L` (`fp16`, FP32 pos + `int8`) | `x (1, 20480, 290)`, `valid_mask (1, 20480)`, `ev_feats (1, 4096, 48)`, `ev_times (1, 4096)`, `ev_mask (1, 4096)` | same 8 heads at `T=20480` / `T/2=10240` |
| `beat_metre_transformer` | `MidiToScore_BeatMetre.mlpackage` (**strict `fp32`**, off-ANE) | `x_beats (1, 1024, 138)`, `valid_mask (1, 1024)` | `downbeat_logits (1, 1024)`, `grouping_logits (1, 1024, 10)`, `octave_logits (1, 1024, 3)`, `written_ts_logits (1, 1024, 18)` |
| `model2_pass1` | `MidiToScore_NoteRefinerPass1.mlpackage` (`fp16` + `int8`) | `x (1, 512, 64)`, `valid_mask (1, 512)` | `onset_logits (1, 512, 29)`, `scale_logits (1, 3)`, `staff_logits (1, 512, 2)` |
| `model2_pass2` | `MidiToScore_NoteRefinerPass2.mlpackage` (`fp16` + `int8`) | `x (1, 512, 102)`, `valid_mask (1, 512)` | `duration_log_q (1, 512)`, `duration_logits (1, 512, 25)`, `ottava_logits (1, 512, 3)`, `spelling_logits (1, 512, 7)`, `voice_logits (1, 512, 514)` |

### Tests & CI

GitHub Actions (`.github/workflows/ci.yml`) runs these four checks on every push and pull request:

```bash
cargo test --workspace --release
cargo build -p score-ffi --release
cc -std=c11 -Wall -Wextra -Werror -I crates/score-ffi/include crates/score-ffi/tests/c_abi_smoke.c target/release/libscore_ffi.a -lpthread -ldl -lm -o /tmp/mts_c_abi_smoke && /tmp/mts_c_abi_smoke && rm -f /tmp/mts_c_abi_smoke
JAX_PLATFORMS=cpu python -m pytest -v scorer/tests/ scorer/m2/tests/
```

---

## License & Dataset Provenance

- **Code:** [MIT License](LICENSE).
- **`v1.2.0` Prototype Weights:** Trained on anti-leakage-cleaned splits from [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0), [PERiScoPe v1.1](https://github.com/CPJKU/periscope) (non-commercial research), [ATEPP v1.2](https://github.com/Boren-Xue/ATEPP) (CC BY 4.0), [Vienna 4x22](https://github.com/CPJKU/vienna4x22) (CC BY 4.0), filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0), [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (CC BY-NC-SA 4.0), [POP909](https://github.com/music-x-lab/POP909-Dataset) (MIT), [Jazz Trio Database v0.2](https://github.com/HuwCheston/Jazz-Trio-Database) (MIT), and Gangqinpu (CC BY-NC-SA 4.0). Because `(n)ASAP`, `PERiScoPe`, `MAESTRO v3`, and `Gangqinpu` carry non-commercial / research-only terms, the released weights are for open-source hobby and research use only.
