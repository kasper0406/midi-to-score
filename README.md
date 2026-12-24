# Midi-to-Score

**Midi-to-Score (`v2.0.0`)** converts solo-piano MIDI — clean performances or real-world audio transcriptions from [audio-to-midi](https://github.com/kasper0406/audio-to-midi) — into DTD-validated **MusicXML 3.1** across classical, pop, and jazz repertoire. It pairs a compact **11.58M-parameter (`11,576,242`)** factored neural stack in [JAX](https://github.com/jax-ml/jax) / [Flax NNX](https://flax.readthedocs.io/) with a unified **Rust scoring engine & C ABI** (`crates/`, exposed to Python via `scorer._native` and to Swift/iOS 18 via `crates/score-ffi` + `ios/MidiToScore/`).

All **7 neural graphs** export to static-shape **StableHLO MLIR** (`0` `while`, `0` dynamic `gather`, `0` `scatter`, `0` `custom_call`) for on-device **Core ML / Apple Neural Engine** execution, while the Rust reconciler resolves beats, bars, and multi-metre changes in milliseconds and supports interactive user overrides (downbeat locks, bar grouping, tempo scaling, fermatas, and notation-only key/clef locks) for sheet editing.

---

## Architecture & Approach

```mermaid
flowchart LR
    A["Solo Piano MIDI<br/>Silence Trim (0.35 s pre-roll)<br/>Preserves Pickups + Audio Sync"] --> B["Model 1 Long: small (5.62M)<br/>Mixed-Bucket XS/S/M YaRN RoPE<br/>290-ch Frames + Event Clusters"]
    B --> C["55-bin Auto-Slow + bs2_cap8000<br/>Rust Semi-Markov Reconciler<br/>+ 48-dim Phase Level Selector"]
    C --> D["Multigenre BeatMetre (4.74M, FP32)<br/>138-ch Conv+RoPE + 8-Class Phase<br/>full + w_nom1=0.35 → Phase-Resync DP"]
    D --> E["Two-Pass Note Refiner (1.22M)<br/>Pass 1: Onset · Staff · Scale<br/>Pass 2: Dur · Voice Pointer · Ottava"]
    E --> F["Deterministic Engraving<br/>ps13 Spelling · Key / Tempo / Clef / Ottava<br/>→ Validated MusicXML 3.1"]
```

- **Factored compact stack (`11,576,242` params across 7 static graphs):** Whole-piece `LongHorizonM1V14v2` (`small`, `5,619,184` params, `d_model=192`, mixed-bucket `XS/S/M` YaRN RoPE training, `55`-bin IBI head), a 3-member `138`-ch multigenre `BeatMetreEnsembleV9b` (`4,736,181` params, strictly FP32, **8-class within-bar phase head** `phase_logits [1, 1024, 8]`, `stop_gradient` removed from grouping–TS compatibility), and a streamlined `TwoPassNoteRefinerNNX` (`0.52M + 0.70M = 1,220,877` params) whose `102`-dim Pass 2 emits strictly 3 heads (`duration_logits`, `voice_logits`, `ottava_logits`; dead `duration_log_q` and `spelling_logits` removed in favor of deterministic `ps13` spelling).
- **Mixed precision & fail-closed contracts:** Per-channel symmetric **INT8 weight-only quantization** on Model 1 (**`5.766 MiB`** selective-blocks INT8: `54` INT8 + `178` FP16 tensors) and Model 2, keeping positional math and **`BeatMetre` strictly FP32** (off-ANE via `.cpuAndGPU`). `v2.0.0` contracts enforce mandatory `phase_logits [.., 8]`, `ottava_logits`, `extra_dim == 38`, and locked DP parameters (`tight_dw12_gw10_b100_mc160_pr28`, `downbeat_logit_bias=0.0`, `w_nom1=0.35`, lazy `nom1`) across Rust, C ABI, Swift, and Python.
- **Pure-Rust 2-candidate Level Selector (`A_prim_dn|ph48`, `tau=0.6`):** Embedded `48 -> 32 -> 1` SiLU MLP over DP, symbolic, and 8-way BeatMetre phase features (`crates/score-rhythm/src/reconcile/level_selector.rs`), comparing the primary beat grid against a forced `duration_normalize=true` alternative with zero extra neural graph overhead.
- **Deterministic engraving & unified runtime (`crates/` + `ios/MidiToScore/`):** Mid-piece key-signature, tempo, per-staff clef (`G2 ↔ F4`), and `8va/8vb` ottava segmentation, audio-sync-preserving silence trimming, pickup measures, Python-free C ABI v1 (`MTS_ABI_VERSION == 1`), and Swift 6 / iOS 18+ SwiftPM wrapper driving the same Rust engine used by Python evaluation and CLI scoring.

---

## Benchmarks (`v2.0.0`, M1 Selective-Blocks INT8 `5.766 MiB`)

Evaluated end-to-end via the live Rust `NativeSession` pipeline (`v2.0.0`, strict FP32 `BeatMetre`, selective-blocks INT8 `Model 1` at **`5.766 MiB`**, `0` errors, `0` NaN/Inf). All rhythm cells report **group-macro means** with **95% group bootstrap CIs** (`B=5,000`; item-mean in parentheses).

### Single-Shot Sealed Holdouts (zero-overlap audited subsets)

| Sealed Split (Group Key) | Beat CMLt | Beat AMLt | Beat F1 | DB F1 | TS (non-mix) | BPB Exact | Segs/Piece |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CAL143`** (`140` / `50` works) | **69.76%** `[60.0, 78.5]` *(item 68.95%)* | **81.26%** `[74.1, 87.3]` | **84.44%** `[80.1, 88.4]` | **72.12%** `[65.6, 78.3]` | **63.19%** `[50.7, 75.0]` | **75.33%** `[64.7, 84.7]` | **1.01** |
| **`NBM-DEV`** (`361` / `49` comp grp) | **56.26%** `[47.4, 64.8]` *(work 53.48%, item 54.58%)* | **68.92%** `[61.4, 75.8]` | **75.68%** `[71.1, 80.1]` | **69.84%** `[64.2, 75.5]` | **72.43%** `[61.2, 82.8]` | **77.28%** `[67.2, 86.4]` | **1.01** |
| **`Gangqinpu test`** (`413` / `364` grp) | **77.57%** `[73.9, 81.1]` *(item 78.43%)* | **88.31%** `[86.1, 90.4]` | **89.19%** `[87.6, 90.8]` | **84.75%** `[82.7, 86.7]` | **84.52%** `[80.7, 88.2]` | **86.17%** `[82.4, 89.7]` | **1.02** |

- **Model 2 aligned (`Gangqinpu test` zero-overlap, `413` / `364` groups):** Staff **`95.08%`**, Voice **`90.50%`**, Duration **`89.25%`**, **MUSTER MeanER `4.96%`** (strict `4.97%`).
- **`Gangqinpu test` `human_like` subset (`80` clean / `71` grp):** CMLt **`78.34%`** `[70.4, 85.6]`, AMLt **`86.81%`**, DB F1 **`85.67%`**, TS **`87.32%`**, BPB **`88.73%`**.

> *Step 0 anti-leakage audit disclosure:* Zero-overlap subsets exclude exact ID/work/title and `8-gram >= 25` matches against all rhythm training pools: `CAL143` excluded `3/143` (*Scott Joplin: Fig Leaf Rag* in `gangqinpu_train`; full INT8 `CMLt 70.28%`, FP32 `71.07%`), `NBM-DEV` excluded `43/404` (`42` Bach Inventions BWV 773/775/776/786 in `combined_aligned_classical_v1` + `1` Chopin Prelude Op.28 No.4 in `carve80_train`; full comp INT8 `CMLt 57.78%`), and `Gangqinpu test` excluded `13/426` (`10` exact titles in `gangqinpu_train` + `3` 8-gram matches in `carve80_train`; full INT8 `CMLt 77.94%`, MUSTER ER `4.96%`). Model 2 was evaluated only on `Gangqinpu test` (`0` overlap with `m2_v20_clean_train_grids`).

### Clean Dev Set (model-selected, `1,473` items)

| Clean Dev Set (Group Key) | Beat CMLt | Beat AMLt | Beat F1 | DB F1 | TS (non-mix) | BPB Exact | Segs/Piece |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`carve80`** (`909` / `80` grp) | **61.89%** `[54.6, 68.9]` *(item 57.02%; 104w 60.80%)* | **71.94%** `[66.3, 77.3]` | **79.41%** `[75.8, 82.9]` | **66.50%** `[60.9, 72.0]` | **78.34%** `[69.7, 86.1]` | **78.92%** `[71.1, 86.0]` | **1.03** |
| **`POP909 dev`** (`90` / `33` artists) | **80.28%** `[70.0, 89.9]` *(item 77.98%)* | **91.66%** `[84.3, 96.9]` | **90.68%** `[86.2, 94.6]` | **70.17%** `[61.6, 77.8]` | — *(meta is `bpb,qpb`)* | **95.91%** `[89.1, 100.0]` | **1.00** |
| **`JTD dev_strict`** (`84` / `3` pianists) | **78.12%** `[73.6, 86.8]` *(item 78.52%; n=80 dedup 80.16%)* | **81.09%** `[73.8, 89.9]` | **86.49%** `[81.7, 92.8]` | **38.15%** *(manual-27; 84-auto 42.01%)* | **97.56%** `[92.7, 100.0]` | **98.37%** `[95.1, 100.0]` | **1.00** |
| **`GQP val`** (`390` / `336` groups) | **76.66%** `[72.8, 80.4]` *(item 78.03%)* | **89.21%** `[87.1, 91.1]` | **88.79%** `[87.1, 90.5]` | **84.74%** `[82.4, 87.0]` | **82.74%** `[78.6, 86.8]` | **84.23%** `[80.2, 88.1]` | **1.01** |

- **Model 2 aligned (`GQP val`, `390` / `336` groups):** Staff **`95.69%`**, Voice **`90.11%`**, Duration **`88.44%`**, **MUSTER MeanER `4.54%`**.
- All 3-genre `score_midi.py --validate` MusicXML 3.1 DTD smoke tests pass (`valid=True` on classical, pop, and jazz). Dev-only manifests & loaders live in `scorer/m2/manifests/` and `scorer/m2/corpora/`.

---

## Pre-trained Models (`v2.0.0`)

Download from [GitHub Releases](https://github.com/kasper0406/midi-to-score/releases):

- **`MidiToScore_v2.0.0_checkpoints.tgz`** (`40.85 MiB`) — Python/JAX checkpoints (`checkpoints/*.pkl`), `runtime_config.json`, `MANIFEST.json`, and `SHA256SUMS`.
- **`MidiToScore_v2.0.0_stablehlo.tgz`** (`121.77 MiB`) — 7 static FP32 StableHLO graphs (`stablehlo/*.mlir`), `stablehlo/runtime_config.json`, `stablehlo/MANIFEST.json`, and `SHA256SUMS`.

```bash
tar -xzf MidiToScore_v2.0.0_checkpoints.tgz
tar -xzf MidiToScore_v2.0.0_stablehlo.tgz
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
python scripts/verify_ios_coreml_parity.py --coreml-dir ./coreml_models --strict-fixtures

# Build iOS XCFramework on macOS (Swift 6 / iOS 18+ SwiftPM package in ios/MidiToScore/)
./scripts/build_xcframework.sh
```

| Model Key | Core ML Package / Precision | Inputs (`float32`) | Outputs (`float32`, exact order) |
|---|---|---|---|
| `model1_long_beat_tracker:XS` | `MidiToScore_BeatTrackerLong.mlpackage` fn `XS` (`fp16`, FP32 pos + `int8`) | `x (1, 3072, 290)`, `valid_mask (1, 3072)`, `ev_feats (1, 1024, 48)`, `ev_times (1, 1024)`, `ev_mask (1, 1024)` | `event_logits (1, 3072, 3)`, `grouping_logits (1, 1536, 10)`, `ibi_logits (1, 3072, 55)`, `phase_sc (1, 3072, 2)`, `subbeat_logits (1, 3072)`, `subframe (1, 3072)`, `ts_change_logits (1, 1536)`, `written_ts_logits (1, 1536, 18)` |
| `model1_long_beat_tracker:S` | `MidiToScore_BeatTrackerLong.mlpackage` fn `S` (`fp16`, FP32 pos + `int8`) | `x (1, 6144, 290)`, `valid_mask (1, 6144)`, `ev_feats (1, 1536, 48)`, `ev_times (1, 1536)`, `ev_mask (1, 1536)` | same 8 heads at `T=6144` / `T/2=3072` |
| `model1_long_beat_tracker:M` | `MidiToScore_BeatTrackerLong.mlpackage` fn `M` (`fp16`, FP32 pos + `int8`) | `x (1, 12288, 290)`, `valid_mask (1, 12288)`, `ev_feats (1, 3072, 48)`, `ev_times (1, 3072)`, `ev_mask (1, 3072)` | same 8 heads at `T=12288` / `T/2=6144` |
| `model1_long_beat_tracker:L` | `MidiToScore_BeatTrackerLong.mlpackage` fn `L` (`fp16`, FP32 pos + `int8`) | `x (1, 20480, 290)`, `valid_mask (1, 20480)`, `ev_feats (1, 4096, 48)`, `ev_times (1, 4096)`, `ev_mask (1, 4096)` | same 8 heads at `T=20480` / `T/2=10240` |
| `beat_metre_transformer` | `MidiToScore_BeatMetre.mlpackage` (**strict `fp32`**, off-ANE) | `x_beats (1, 1024, 138)`, `valid_mask (1, 1024)` | `downbeat_logits (1, 1024)`, `grouping_logits (1, 1024, 10)`, `octave_logits (1, 1024, 3)`, `phase_logits (1, 1024, 8)`, `written_ts_logits (1, 1024, 18)` |
| `model2_pass1` | `MidiToScore_NoteRefinerPass1.mlpackage` (`fp16` + `int8`) | `x (1, 512, 64)`, `valid_mask (1, 512)` | `onset_logits (1, 512, 29)`, `scale_logits (1, 3)`, `staff_logits (1, 512, 2)` |
| `model2_pass2` | `MidiToScore_NoteRefinerPass2.mlpackage` (`fp16` + `int8`) | `x (1, 512, 102)`, `valid_mask (1, 512)` | `duration_logits (1, 512, 25)`, `ottava_logits (1, 512, 3)`, `voice_logits (1, 512, 514)` |

To re-export StableHLO directly from JAX checkpoints:

```bash
JAX_PLATFORMS=cpu python -m scorer.m2.export_nnx \
  --model1-long-ckpt checkpoints/model1_long_beat_tracker.pkl \
  --beat-metre-ckpt checkpoints/beat_metre_transformer.pkl \
  --model2-ckpt checkpoints/model2_note_refiner.pkl \
  --output-dir ./stablehlo
```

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
- **`v2.0.0` Prototype Weights:** Trained on anti-leakage-cleaned splits from [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0), [PERiScoPe v1.1](https://github.com/CPJKU/periscope) (non-commercial research), [ATEPP v1.2](https://github.com/Boren-Xue/ATEPP) (CC BY 4.0), [Vienna 4x22](https://github.com/CPJKU/vienna4x22) (CC BY 4.0), filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0), [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (CC BY-NC-SA 4.0), [POP909](https://github.com/music-x-lab/POP909-Dataset) (MIT), [Jazz Trio Database v0.2](https://github.com/HuwCheston/Jazz-Trio-Database) (MIT), and Gangqinpu (CC BY-NC-SA 4.0). Because `(n)ASAP`, `PERiScoPe`, `MAESTRO v3`, and `Gangqinpu` carry non-commercial / research-only terms, the released weights are for open-source hobby and research use only.
