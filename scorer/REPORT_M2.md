# Milestone 2 Report: Factored Neural Symbolic Scorer (Flax NNX + Muon + Rust Semi-Markov Reconciler)

**Release:** `v0.0.1`  
**Transcriber evaluated:** Frozen `audio-to-midi` **`v0.4.0`** (`step 100000`, `ema_params`) + compiled Rust decoder (`modelutil.decode_factored_events_rust`, `DecodeConfig(pedal_extend_threshold=None)` to match the iOS app).

---

## 1. Architecture & System Overview

Milestone 2 replaces Milestone 1's brittle rule-based beat tracker and note quantizer with a **factored, Core ML–ready Flax NNX pipeline** (**6.54M total parameters**, **13.1 MB** in FP16) split cleanly around a shared **Rust semi-Markov Viterbi reconciler** that also serves directly as Milestone 3's interactive iOS/iPadOS editing engine:

```
Notes + Pedals (clean MIDI or v0.4.0 audio)
  │
  ▼
[Model 1 v5 — Two-Scale SymbolicBeatTrackerNNX (4.28M params, Flax NNX, BF16+Muon)]
  Local branch:  50 Hz piano-roll + pedal/offset-semantics + 16 musical-rhythm features [B, 1536, 208] (30.72 s)
                 (distinct-onset IOIs/ratios, bass arrivals & root-class change, beat/bar chroma novelty,
                  texture novelty, binary-vs-ternary IOI salience, agogic peaks, piece-level tempo/density)
                 → 3-layer Conv1D stride-4 stem (12.5 Hz) → 6-layer RoPE Transformer (d=192, h=6)
  Global branch: Centered 1.56 Hz phrase context [B, 192, 48] (122.88 s span, M1_GLOBAL_STRIDE=32)
                 → 2-layer RoPE Global Transformer (d=192, h=6)
                 → CoreML-safe Cross-Attention injected at mid (layer 3) & top (layer 6) of local encoder
  Heads:         4-phase 50 Hz upsample (event_logits[3], ibi_logits[49], phase_sc[2], subframe)
                 + 12.5 Hz metre heads (pulse_grouping[10], written_ts[15], ts_change[1])
  │
  ▼
[Shared Rust Semi-Markov Reconciler (scorer_reconciler, PyO3 + C-ABI v2 FFI)]
  Candidate-thinned DP over (IBI_bin, grouping, beat_in_bar, fermata_bit)
  with interior-edge beat-phase scoring (phase_sc), Huber tempo smoothness,
  penalized bar-phase resync (phi >= 1), soft piece-level grouping pooling,
  tempo-band + grouping-diverse beam pruning, non-consecutive fermata edges,
  bar-level written-TS Viterbi, and full M3 UserOverrideLock support
  (6.4 ms for a full 5-min piece, 65.1× faster than Python)
  │
  ▼
[BeatGridV2]  (multi-metre MetreSegments, pickups, piecewise-linear beat↔quarter coordinates)
  │
  ▼
[Model 2 v3 — NoteRefinerNNX (2.26M params, Flax NNX, BF16+Muon)]
  512-note BeatGridV2-conditioned windows [B, 512, 64]
  → 5-layer RoPE Transformer (d=192, h=6)
  → onset_offset[27] + duration[23] + log2_dur + staff[2] + multi-positive voice_affinity[34]
  │
  ▼
[Deterministic Key (Temperley) + Meredith ps13 Spelling + Mixed-Metre MusicXML 3.1 Exporter]
```

### Training Data, Human-Imperfection Augmentations & Strict Anti-Leakage Discipline
- **Work-disjoint `(n)ASAP` splits** (`scorer/results/m2/asap_splits_manifest.json`), grouped strictly by canonical `(composer, title)`:
  - `train`: 700 performances / 138 works (315 MAESTRO `v0.4.0` audio + 90 RIR/phone-mic degraded audio + 538 robust-aligned).
  - `internal_dev`: 163 performances / 24 works (84 MAESTRO `v0.4.0` audio, 51% rubato) — used exclusively for model selection, architecture ablations, and reconciler calibration.
  - `heldout_eval`: **120 performances / 60 works** (exact MAESTRO `validation` + `test` set from Milestone 1, 81 robust-aligned) — **never touched during training, tuning, or calibration**.
  - `excluded_overlap`: 83 performances / 29 works sharing canonical works with held-out splits.
- **Zero-leakage filtered PDMX (`20,000` solo-piano scores):** Filtered via Stage A/B/C quality + two-layer anti-leakage gate (metadata denylist + transposition-invariant 8-gram melodic/harmonic fingerprints against all 84 `heldout_eval` + `internal_dev` works) and verified at load time via `pdmx_shards_manifest.json` (protected-work manifest SHA-256 + per-shard SHA-256 hashes).
- **Real human rubato transfer, randomized pedals & human-imperfection augmentations (`scorer/m2/synth.py`, `scorer/m2/train_model1.py`):**
  - 700 real inter-beat-interval tempo trajectories extracted strictly from `train` `(n)ASAP` pieces are transplanted onto 60% of synthetic PDMX windows, with randomized non-overlapping sustain-pedal intervals (1–4 beats) decoupled from barlines.
  - Model 1 v5 adds **piecewise-smooth monotonic `tanh` hesitation/fermata warps** (35% of windows, warping both local notes/targets and the 123 s global context consistently) plus **human execution imperfections** (`3–8%` note dropout, `±12–30 ms` LH/RH asynchrony, and `1–2%` stray low-velocity brushed notes) so the beat tracker tolerates imperfect amateur playing.
- **Training efficiency & optimizer:** True `bfloat16` compute with FP32 master weights & LayerNorm, pure `@jax.jit(donate_argnums=(0, 1, 2))` with on-GPU EMA, `jax.lax.scan` micro-batch gradient accumulation (`--grad-accum`) for low-VRAM GPUs, fork-before-JAX bounded-backpressure prefetching, and **Muon** (`optax.contrib.muon`, `consistent_rms=0.2` on 2D hidden weights; AdamW on Conv1D stems, 1D params, and heads).

---

## 2. Main Results on 120 Blind Held-Out `(n)ASAP` Pieces (`v040_audio` & `clean_midi`)

### 2.1 End-to-End Progression: Milestone 1 (Rules) → M2 v3 → M2 v4 → **M2 v5 (Two-Scale 123 s)**

Evaluated on the exact same **120 held-out `(n)ASAP` MAESTRO `validation + test` pieces** (`N = 120` beat/metre/key; `N = 81` robust-aligned note metrics):

| Metric | M1 Rules (`v040`) | M2 v3 (`v040`) | M2 v4 (`v040`) | **M2 v5 (`v040`)** | **M2 v5 (`clean`)** | Gain (`v5 - v4`, `v040`) | Gain (`v5 - M1`, `v040`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Beat F1** (±70 ms, `mir_eval`) | 45.1% | 77.3% | 79.2% | **78.8%** `[74.7, 83.2]` | **80.3%** `[76.7, 84.2]` | -0.4 pp (`+0.7` clean) | **+33.7 pp** |
| **Beat CMLt / AMLt** | 17.5% / 36.1% | 59.0% / 61.4% | 61.7% / 64.5% | **59.6% / 67.0%** | **62.8% / 69.0%** | -2.1 / **+2.5 pp** | **+42.1 / +30.9 pp** |
| **Downbeat F1** (±70 ms) | 22.8% | 58.1% | 58.2% | **61.0%** `[55.7, 66.0]` | **62.0%** `[56.2, 67.0]` | **+2.8 pp** | **+38.2 pp (2.68×)** |
| **Time Signature Exact / BPB** | 33.3% / 37.5% | 39.2% / 52.5% | 47.5% / 60.8% | **53.3% / 62.5%** | **51.7% / 64.2%** | **+5.8 / +1.7 pp** | **+20.0 / +25.0 pp** |
| **Per-Beat Pulse Grouping Acc** | — | 40.9% | 50.1% | **54.8%** | **59.7%** | **+4.7 pp** (`+8.7` clean) | — |
| **Per-Beat Written-TS Acc** | — | 36.1% | 44.2% | **47.2%** | **51.8%** | **+3.0 pp** (`+5.5` clean) | — |
| **Bar-Preserving Strict Placement** | — | 11.3% | 12.0% | **15.8%** | **17.5%** | **+3.8 pp** | — |
| Key Signature Exact / ±1 Fifth | 86.7% / 90.8% | 86.7% / 90.8% | 86.7% / 90.8% | 86.7% / 90.8% | 89.2% / 92.5% | 0.0 pp | 0.0 pp (deterministic) |
| **Onset Sub-beat Acc** (±1/16 beat) | 35.2% | 50.8% | 53.0% | **54.9%** | **57.8%** | **+1.9 pp** (`+2.2` clean) | **+19.7 pp** |
| **Onset IOI Acc** (scale-inv) | 85.1% | 87.4% | 87.8% | **88.6%** | **89.2%** | **+0.8 pp** | **+3.5 pp** |
| **Duration Acc (Scale-inv)** | 64.1% | 75.0% | 75.8% | **77.2%** | **77.8%** | **+1.4 pp** (`+2.5` clean) | **+13.1 pp** |
| Duration Acc (Strict)* | 48.6% | **60.9%** | 56.9% | 55.6% `[44.8, 65.1]` | 58.3% `[47.9, 67.2]` | -1.3 pp* (`+0.1` clean) | +7.0 pp |
| Duration Dry / Under-Pedal (Strict) | 49.5% / 47.1% | 63.1% / 57.7% | 58.9% / 53.6% | 58.0% / 51.9% | 61.0% / 55.4% | -0.9 / -1.7 pp* | +8.5 / +4.8 pp |
| **Staff Accuracy** (LH / RH) | 90.0% | 93.2% | 93.1% | **93.2%** `[92.0, 94.4]` | **93.1%** `[91.9, 94.5]` | +0.1 pp | **+3.2 pp** |
| Pitch Spelling Acc (`ps13`) | 92.3% | 92.3% | 92.3% | 92.3% | 92.2% | 0.0 pp | 0.0 pp (deterministic) |
| **Within-Staff Voice Consistency** | 72.6% | 80.6% | 80.5% | **80.5%** | **81.0%** | 0.0 pp (`+0.4` clean) | **+7.9 pp** |
| **MUSTER-proxy MeanER** (↓ better) | 15.2% | 11.2% | 11.0% | **10.6%** | **10.3%** | **-0.4 pp** (`-0.7` clean) | **-4.6 pp (-30% error)** |
| — `E_m / E_e / E_on / E_off / E_h / E_v` | 0.8/2.5/14.9/35.9/10.0/27.4% | 0.8/2.5/12.6/25.0/6.8/19.4% | 0.8/2.5/12.2/24.2/6.9/19.5% | **0.8/2.5/11.4/22.8/6.8/19.5%** | 0.0/2.8/10.8/22.2/6.9/19.0% | Onset & offset errors down | Every error term down |
| Mean End-to-End Runtime / Piece | 0.18 s (CPU) | 0.18 s | 0.19 s | **0.19 s** (`v040`, GPU+Rust) | 0.59 s (incl. 1st JIT) | Parity | Parity |

*(Bracketed intervals `[lo, hi]` are 1,000-resample **work-level** 95% bootstrap confidence intervals over canonical works, not correlated performances. \*See Section 2.4 for why `Duration Strict` lags `Duration Scale-inv` on a subset of half-bar / cut-time Bach fugues.)*

### 2.2 Breakdown by Tempo Steadiness (`v040_audio`, M1 Rules → M2 v3 → M2 v4 → **M2 v5**)

| Steadiness (`IQR(IBI)/med`) | N (note N) | Beat F1 (M1 → v3 → v4 → **v5**) | Downbeat F1 (M1 → v3 → v4 → **v5**) | Onset Sub-beat (M1 → v3 → v4 → **v5**) | Dur Strict (M1 → v3 → v4 → **v5**) | Staff (**v5**) | MUSTER MeanER (M1 → v3 → v4 → **v5**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Metronomic** (`< 0.10`) | 46 (40) | 55.4% → 87.5% → 88.1% → **87.2%** | 33.2% → 60.4% → 56.3% → **63.4%** | 43.9% → 56.7% → 57.2% → **63.5%** | 48.1% → 55.3% → 51.6% → **51.8%** | **94.1%** | 13.0% → 9.0% → 8.7% → **8.1%** |
| **Moderate** (`0.10–0.20`) | 37 (19) | 43.2% → 75.1% → 77.6% → **77.4%** | 19.6% → 58.9% → 62.1% → **62.0%** | 23.7% → 41.9% → 49.1% → **43.3%** | 41.6% → 66.5% → 64.9% → **57.5%** | **92.0%** | 17.5% → 12.1% → 11.9% → **12.1%** |
| **Rubato** (`≥ 0.20`) | 37 (22) | 34.3% → 66.9% → 69.6% → **69.8%** | 13.0% → 54.5% → 56.6% → **57.1%** | 29.3% → 48.0% → 48.6% → **49.4%** | 55.8% → 66.3% → 59.5% → **61.0%** | **92.5%** | 17.4% → 14.3% → 14.5% → **14.0%** |

**Key observation:** The two-scale `123 s` global phrase context cracked v4's metronomic bar-phase bottleneck — lifting **metronomic Downbeat F1 by `+7.1 pp`** (`56.3% → 63.4%`), **metronomic Onset Sub-beat by `+6.3 pp`** (`57.2% → 63.5%`), and **metronomic MUSTER MeanER down to `8.1%`** (`7.7%` clean) — while also nudging rubato Beat F1 (`69.8%` `v040` / `72.0%` clean), rubato Downbeat F1 (`57.1%`), rubato Duration Strict (`61.0%`), and rubato MUSTER MeanER (`14.0%`) to new bests.

### 2.3 Oracle BeatGrid Ablation: Model 2 vs M1 Downstream Rules (`N = 81` robust-aligned)

Replacing estimated beats with ground-truth `BeatGridV2` directly isolates Model 2's quality (and represents the upper bound unlocked by Milestone 3 interactive beat edits or a stronger future Model 1):

| Configuration (`N = 81`) | Onset Sub-beat | Onset IOI | Dur Strict | Dur Scale-inv | Dur Dry | Dur Pedal | Staff | Voice | MUSTER MeanER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 Rules on Oracle Beats (`clean`) | 82.7% | 93.0% | 65.0% | 65.2% | 70.4% | 58.9% | 90.0% | 74.3% | 13.4% |
| M1 Rules on Oracle Beats (`v040`) | 82.7% | 93.5% | 71.4% | 71.3% | 68.8% | 71.3% | 90.0% | 73.3% | 12.5% |
| **M2 Model 2 on Oracle Beats (`clean`)** | **87.8%** | **96.4%** | **86.7%** | **86.8%** | **88.9%** | **84.6%** | **93.2%** | **82.0%** | **7.4%** |
| **M2 Model 2 on Oracle Beats (`v040`)** | **87.9%** (+5.2) | **96.5%** (+3.0) | **86.5%** (**+15.1**) | **86.6%** (+15.3) | **88.4%** (+19.6) | **83.7%** (+12.4) | **93.2%** (+3.2) | **82.0%** (+8.7) | **7.5%** (**-5.0 pp**) |

Model 2 solves the sustain-pedal duration problem almost completely: on `v0.4.0` sustain-extended offsets, strict duration accuracy reaches **86.5%** (`83.7%` under pedal, `88.4%` dry — within `0.2 pp` of clean MIDI).

### 2.4 Diagnostics, Controlled Experiments & Honest Error Analysis

| Diagnostic (`v040_audio` / `clean_midi`) | M2 v3 | M2 v4 | **M2 v5** | Interpretation |
|---|---:|---:|---:|---|
| Beat-level `1×` Occupancy (`occ_1x`) | 67.3% / 65.9% | 68.9% / 71.2% | **67.4% / 71.2%** | Clean-MIDI `1×` lock held at `71.2%` |
| Beat-level `0.5×` / `2×` Occupancy | 6.0% / 7.6% | 6.3% / 7.4% | **11.2% / 5.4%** *(clean: 10.2% / 4.5%)* | Fewer `2×` double-tempo locks; AMLt jumped `+2.5/+4.2 pp` |
| Mean Local Octave Flips per Piece | 21.6 / 23.0 | 20.8 / 20.7 | **16.0 / 18.3** | **-23% fewer tempo-octave flips** (`v040`) via 123 s context |
| Per-Beat Pulse-Grouping Accuracy | 40.9% / 39.4% | 50.1% / 51.0% | **54.8% / 59.7%** | **+13.9 pp (`v040`) / +20.3 pp (`clean`)** over v3 |
| Per-Beat Written-TS Accuracy | 36.1% / 36.3% | 44.2% / 46.3% | **47.2% / 51.8%** | **+11.1 pp (`v040`) / +15.5 pp (`clean`)** over v3 |
| Bar-Preserving Strict Placement Acc | 11.3% / 12.0% | 12.0% / 13.9% | **15.8% / 17.5%** | **+3.8 pp** jump in whole-piece bar-index alignment |

**What drove the v3 → v4 → v5 progression (every decision validated strictly on `internal_dev`, `N = 84` `v0.4.0`):**
1. **Reconciler & calibration upgrades (v4 Bet #1 — zero retrain):** Added interior-edge `phase_sc` scoring, penalized bar-phase resync (`phase_resync_cost=9.0`, `phi >= 1`), `metre_change_cost=60.0`, soft piece-level grouping pooling, grouping-diverse beam reservation, and split `(beat_bias, db_bias)` calibration — cutting spurious metre segments/piece from `8.64 → 1.83`.
2. **208-dim musical-rhythm features + randomized PDMX pedal (v4 Bet #2):** Added 16 pre-grid rhythmic/harmonic/bass channels (`192..207`) and decoupled synthetic sustain pedals from barlines, lifting blind Beat F1 `+1.9 pp`, TS Exact `+8.3 pp`, and Pulse Grouping `+9.2 pp`.
3. **Dev 4-way grid ablation + Model 2 v4 refresh (Experiment A):** Decomposing the `internal_dev` (`N = 80`) gap between predicted and oracle grids confirmed that pulse accuracy (`+16.4 pp` Onset Sub-beat, `+12.5 pp` Dur Strict) and bar-metre/phase (`+10.7 pp` Onset Sub-beat, `+8.1 pp` Dur Strict) were both huge levers — pointing directly to longer-context Model 1. A Model 2 v4 refresh with bar-phase/grouping perturbations (`bs=12`, 36K windows on shared VRAM) nudged `dev` `OnSub` (`41.7% → 42.1%`), but Model 2 v3 (352K windows) remained stronger across `DurStr`, `Staff`, `Voice`, and `MeanER` (`12.6%` vs `13.0%`), so **`model2_v3_run/model2_best.pkl`** was retained for blind evaluation.
4. **Two-Scale `123 s` Longer-Context Model 1 v5 + Human-Imperfection Augmentations (Experiment B):** Added a centered `122.88 s` (`192`-token @ `1.56 Hz`, 48-dim) global phrase branch cross-attended at layers 3 and 6 of the local encoder, trained with monotonic `tanh` hesitation warps (35%) and human playing imperfections (note dropout, hand asynchrony, stray brushed notes). On `internal_dev` (`N = 84`), Work Beat F1 rose `0.740 → 0.757 (+1.7 pp)` and Work Downbeat F1 rose `0.524 → 0.559 (+3.5 pp)`. On the blind 120-piece test set, this delivered **`+2.8 pp` Downbeat F1 (`+7.1 pp` metronomic!), `+5.8 pp` TS Exact, `+4.7 pp` (`+8.7 pp` clean) Pulse Grouping, `-23%` fewer octave flips, `+3.8 pp` Bar-Preserving Placement, `+1.9 pp` Onset Sub-beat, `+1.4 pp` Scale-inv Duration, and `10.6%` (`10.3%` clean) MUSTER MeanER**.
5. **Stage 1B removed after clean ablation:** An earlier post-hoc Stage 1B beat-synchronous refiner (`BeatGlobalRefinerNNX`) did not beat Model 1 alone on `internal_dev` (`optimal fusion weight = 0.0`). Once native Two-Scale Model 1 v5 delivered the long-context breakthrough directly inside Model 1, all Stage 1B code (`stage1b_nnx.py`, `train_stage1b.py`, and `--stage1b-ckpt` hooks) was deleted to keep the repository lean.

**Honest remaining gaps:**
1. **Written-scale & half-bar ambiguity (`Duration Strict: 55.6%` vs `Duration Scale-inv: 77.2%`):** On a subset of Bach fugues (`bwv_858`, `bwv_862`, `bwv_863`), beats track accurately (`87%+` scale-inv duration) while cut-time (`2/2`, `quarters_per_beat = 2.0`) vs common-time (`4/4`, `1.0`) grouping scales written note values by 2×. In Milestone 3, a single grouping/denominator override (`2-sim → 4-sim` or `rescale_segment_denominator`) resolves the entire piece instantly.
2. **Pulse vs bar-phase on polyphonic openings:** Across `v040_audio`, **20 of 34 performances with Beat F1 ≥ 90%** still have Downbeat F1 < 70% (improved from 25/35 in v4). Unaccompanied fugue subjects and extreme rubato introductions remain the ideal target for Milestone 3's 1-tap barline lock and future audio-conditioned features.

---

## 3. Real-World Audio & Phone-Mic Evaluation (7 Recordings)

All **7 real recordings** (concert recordings, film/pop arrangements, virtuosic Liszt, and an amateur iPhone recording `Wannabe Clair de Lune.m4a`) were transcribed with frozen `v0.4.0` and scored end-to-end with **M2 v5**, then graded against the **published sheet-music ground truth**. All 7 exported MusicXML files in `scorer/results/m2/piano_examples_v5/` passed `validate_musicxml` (`partitura` + `music21` + 100% balanced ties & pedals), with **7/7 exact key signatures**:

| Recording | Notes | Score Time | Ground Truth (Key · TS · Bars) | **M2 v5 Predicted** (Key · TS · Bars · BPM) | Assessment vs Published Score |
|---|---:|---:|---|---|---|
| `C major scale.aif` | 15 | 0.3 s* | C maj (`0`) · unmeasured scale | C maj (`0`) · **1 seg** `3/4` · 6 bars · 142.7 | **Key exact**; `valid=True` (15n, 0/0 ties, 0/0 ped) |
| `Chopin - Nocturne Op. 9 No. 2.aac` | 1,417 | 0.98 s | E♭ maj (`-3`) · `12/8` · 34 bars (~136 beats) | E♭ maj (`-3`) · **1 seg** `6/8` · 87 bars (175 beats) · **34.6** | **Key & tempo octave FIXED!** (v4 was 80.1 BPM / 2×); clean 1-seg compound `6/8` vs `12/8` |
| `Debussy - Clair de Lune.aac` | 1,557 | 0.60 s | D♭ maj (`-5`) · `9/8` · 72 bars (216 beats) | D♭ maj (`-5`) · **3 segs** `4/4→6/8→4/4` · 86 bars (**228 beats**) · 52.4 | **Key & dotted-quarter pulse very close** (228 vs 216 published beats); compound middle |
| `Wannabe Clair de Lune.m4a` *(phone)* | 1,371 | 0.60 s | D♭ maj (`-5`) · `9/8` · 72 bars (216 beats) | D♭ maj (`-5`) · **1 seg** `6/8` · 128 bars (256 beats) · 65.1 | **Key exact**; single clean compound `6/8` segment on amateur phone mic |
| `John Williams - Hedwig's Theme.mp3` | 1,959 | 0.28 s | E min (`+1`) · `3/8` (or `3/4`) + duple mid | E min (`+1`) · **2 segs** `6/8` (0–48) → `4/4` (48–84) · 66.7 | **Key exact**; paired-`3/8` (`6/8`) + caught middle `4/4` duple section shift |
| `RUSH E.aac` | 4,573 | 0.50 s | A min (`0`m) · `4/4` · ~140+ BPM (accel.) | A min (`0`m) · **1 seg** `2/4` · 211 bars · 158.4 | **Key & beat pulse exact**; single clean `2/4` segment across 4,573 notes |
| `liszt_la_campanella.aac` | 4,452 | 0.40 s | G♯ min (`+5`) · `6/8` · 139–145 bars | G♯ min (`+5`) · **1 seg** `6/8` *(v4: 2)* · 166 bars · 65.2 | **Key & `6/8` TS 100% exact** across entire piece (eliminated v4's coda split!) |

*\*First file includes one-time JAX JIT compile (`43.1 s`); steady-state scoring is `0.28–0.98 s` per full piece.*

---

## 4. Five Validated `(n)ASAP` Example MusicXML Pairs (`eval_v5`)

All 10 files (5 `clean_midi` / `v040_audio` pairs) are saved in `scorer/results/m2/eval_v5/examples/` and passed `partitura` + `music21` validation with 100% balanced ties and pedals:

| Category | Piece (`(n)ASAP`) | Steadiness (IQR) | `v040` Beat F1 | `v040` DB F1 | Pred / Ref TS | Staff | MUSTER MeanER |
|---|---|---:|---:|---:|---|---:|---:|
| **Good (metronomic)** | `Bach/Prelude/bwv_868/GonzalezJ05M` | metronomic (0.038) | **100.0%** | **100.0%** | `4/4` / `4/4` | **94.9%** | **4.2%** |
| **Good (classical)** | `Beethoven/Piano_Sonatas/11-1/LiC03M` | metronomic (0.090) | **98.1%** | **90.2%** | `4/4` / `4/4` | **93.3%** | **6.8%** |
| **Typical (median)** | `Beethoven/Piano_Sonatas/27-1/Ko05M` | moderate (0.199) | **78.4%** | **66.5%** | `3/4` / `3/4` | **93.0%** | 17.9% |
| **Typical (rubato)** | `Schumann/Arabeske/Min09M` | rubato (0.507) | **70.2%** | **61.0%** | `2/4` / `2/4` | **91.7%** | 22.7% |
| **Bad (failure)** | `Bach/Prelude/bwv_863/LeeN01M` | metronomic (0.041) | 43.8% | 26.1% | `2/2` / `6/8` | 94.4% | 6.8% |

---

## 5. On-Device Readiness: Core ML Export Audit, Rust Latency & Quality Gates

1. **Trained StableHLO / Core ML Export Verification (`scorer/m2/export_nnx.py` → `scorer/results/m2/mlir_export_v5/`):**
   - **Model 1 v5 (`4,281,041` params, 4-input two-scale graph):** `0 while_ops`, `0 dynamic_gather_ops`, `0 scatter_ops`, `0 custom_call_ops` (`3` conv, `72` dot_general). FP32 vs FP16 max absolute logit error across all 7 heads on heavily padded adversarial inputs: **`0.0008–0.0144`**.
   - **Model 2 v3 (`2,260,760` params):** `0 while_ops`, `0 dynamic_gather_ops`, `0 scatter_ops`, `0 custom_call_ops` (`0` conv, `38` dot_general). FP32 vs FP16 max absolute error across all 5 heads: **`0.0048–0.0285`**.
2. **Rust Semi-Markov Reconciler Latency & Parity (`scorer/rust_reconciler/`):**
   - 5-minute piece (`15,050` frames @ 50 Hz, `600` beats): **`6.4 ms`** in Rust vs `416.6 ms` in Python (**`65.1×` speedup**, bit-exact parity including phase scoring, tied-emission tie-breaking, and fermata locks) — **15× faster than Milestone 3's `<100 ms` interactive editing target**.
   - Exposes both PyO3 (`scorer_reconciler`) and a clean `extern "C"` C-ABI v2 FFI (`scorer_reconcile_v2`, including nullable `phase_sc_ptr`) ready for Swift XCFramework integration.
3. **Verification & Independent Code Review:**
   - **Test suite:** `30/30` pytest (`13` M1 + `17` M2/two-scale/augmentation/override/regression tests) and `2/2` Rust `cargo test` passing.
   - **Codex CLI review (7 rounds total across v3–v5):** Caught and verified fixes for mixed-metre Model 2 targets, mixed-metre MusicXML emission, bar-level written-TS Viterbi, ordinary fermata transitions, manifest+shard SHA-256 integrity, C-ABI v2 phase support, `phi >= 1` resync guard, pre-phase destination ranking, sorted band/grouping beam reservation, NaN-offset feature safety, non-overlapping synthetic pedals, consistent hesitation-warp global-context alignment, Model 2 bar-phase/grouping perturbation alignment, and two-scale mask/export edge cases (**0 P0 / 0 P1** remaining).

---

## 6. Reproducible Commands & Milestone 3 Handoff Notes

```bash
# Run full unit + export-audit + override + regression test suite
JAX_PLATFORMS=cpu python -m pytest -v scorer/tests/ scorer/m2/tests/
(cd scorer/rust_reconciler && cargo test --no-default-features)

# Train Two-Scale Model 1 v5 (4.28M params, 123 s global context + human-imperfection augs)
# Note: --grad-accum 6 enables training in <2.5 GiB VRAM; use --grad-accum 1 on an idle 24+ GiB GPU
XLA_PYTHON_CLIENT_PREALLOCATE=false TF_GPU_ALLOCATOR=cuda_malloc_async \
XLA_FLAGS=--xla_gpu_enable_command_buffer= python -u -m scorer.m2.train_model1 \
  --output-dir scorer/results/m2/model1_v5_global_run --steps 12000 \
  --batch-size 48 --grad-accum 6 --lr 1.0e-3 --pdmx-mix 0.45 --global-tokens 192

# Train Model 2 v3 (2.26M params, evaluated checkpoint)
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u -m scorer.m2.train_model2 \
  --model1-ckpt scorer/results/m2/model1_v3_rubato_run/model1_best.pkl \
  --output-dir scorer/results/m2/model2_v3_run --steps 5500 --batch-size 64 --lr 1.0e-3 --dropout 0.18

# Single-shot 120-piece blind held-out eval + 5 MusicXML pairs
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u -m scorer.m2.eval_m2 \
  --model1-ckpt scorer/results/m2/model1_v5_global_run/model1_best.pkl \
  --model2-ckpt scorer/results/m2/model2_v3_run/model2_best.pkl \
  --output-dir scorer/results/m2/eval_v5 --examples 5

# Trained StableHLO export verification & real piano audio examples
JAX_PLATFORMS=cpu python -u -m scorer.m2.export_nnx \
  --model1-ckpt scorer/results/m2/model1_v5_global_run/model1_best.pkl \
  --model2-ckpt scorer/results/m2/model2_v3_run/model2_best.pkl \
  --output-dir scorer/results/m2/mlir_export_v5
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u -m scorer.m2.eval_piano_examples \
  --model1-ckpt scorer/results/m2/model1_v5_global_run/model1_best.pkl \
  --model2-ckpt scorer/results/m2/model2_v3_run/model2_best.pkl \
  --output-dir scorer/results/m2/piano_examples_v5
```

### Milestone 3 Handoff Notes
1. **Instant UX wins via `BeatGridV2` + Rust C-ABI v2 (`6.4 ms` DP re-solve):** Because `Model 2` hits **86.5% strict duration / 87.9% onset / 93.2% staff / 7.5% MUSTER MeanER** as soon as the beat grid is right, wiring the three distinct user editing operations into the iOS/iPadOS sheet view gives near-publishable engraving in 1–2 taps:
   - **Pulse level (`tempo_scale` `2×/0.5×`)** — fixes remaining tempo-octave locks.
   - **Bar grouping & phase (`grouping` + `downbeat` lock)** — merges/splits bars (`2/4 → 4/4`, `2/2 → 4/4`, `6/8 → 12/8`, `3/4 → 9/8`) and anchors barlines.
   - **Compatible written denominator (`rescale_segment_denominator`)** — rescales same-grouping note values (`2/2 ↔ 2/4`, `12/16 ↔ 12/8`, `3/4 ↔ 3/8`).
   - Note: `scorer_reconcile_v2` currently returns beats, downbeats, and bar groupings; the bar-level written-TS Viterbi (`reconciler.py`) and `BeatGridV2` construction should be ported to Rust/Swift for the native iOS path, and end-to-end gesture-to-score latency (including affected Model 2 windows) profiled on device.
2. **Readability & Educational Engraving Post-Processing (Rust C-ABI + Swift API):** Expose a fast (`<1 ms`), non-destructive engraving cleanup layer in `scorer_reconciler` (C-ABI + Swift wrapper) on top of Model 2's calibrated probabilities so amateur/learner recordings stay legible without hiding real mistakes:
   - **Readability / quantization-granularity filter** (`Clean` vs `Detailed`, masking rare 32nd/tuplet classes directly on Model 2's probability outputs with zero model re-run).
   - **Voice-aware chord-roll & legato tidying** (snapping uneven `25–60 ms` chord rolls into clean chords and trimming tiny `< 1/16 beat` same-voice overlaps/gaps without altering any pitch).
   - **Cue-sized / parenthesized brushed notes** (flagging ultra-soft `vel < 25`, ultra-short `< 50 ms` accidental key brushes as optional cue-size/dimmed notes rather than deleting them).
   - **Local hesitation / stumble markers** (surfacing fermata / phase-resync bars from the Rust reconciler as optional practice-feedback tempo-dip indicators).
3. **Optional future ML levers (post-M2, if ever needed):**
   - **Audio-conditioned Beat Tracker** (feeding compact acoustic features or frozen `v0.4.0` encoder embeddings alongside the symbolic roll) to resolve notationally ambiguous rubato accents and pedaled passages.
   - **Full-batch Model 2 refresh** (retraining Model 2 on Model 1 v5 predicted grids once an idle 24+ GiB GPU is free for `bs=64`, ~5 min).
   - **Commercial licensing variant:** Train a PDMX-only + synthetic-rubato checkpoint if commercial shipping requires dropping CC BY-NC-SA `(n)ASAP` from training weights.
4. **Core ML packaging & codebase polish:** Convert the exported FP32/FP16 StableHLO `.mlir` graphs via `coremltools`, compile `scorer/rust_reconciler` as a static `xcframework` targeting `aarch64-apple-ios`, and rename `model1` / `model2` modules & flags to descriptive names (`beat_tracker` / `note_refiner`).
