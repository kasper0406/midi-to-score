# Milestone 1 Report: Rule-Based Symbolic Scorer Baseline

**Transcriber evaluated:** Frozen `audio-to-midi` **`v0.4.0`** (`step 100000`, `ema_params`) + compiled Rust decoder (`modelutil.decode_factored_events_rust`, `DecodeConfig(pedal_extend_threshold=None)` to match the iOS app).

---

## 1. Reproducible Single-Command Harness

```bash
python -m scorer.cli \
  --asap-dir /path/to/asap-dataset \
  --maestro-dir /path/to/maestro-v3.0.0 \
  --checkpoint /path/to/audio_to_midi_checkpoints \
  --cache-dir ~/.cache/midi-to-score/transcriptions_v040 \
  --output-dir scorer/results/milestone1 \
  --splits validation test \
  --examples 5
```

- **Evaluation set:** All **120** held-out `(n)ASAP` v2.1 performances backed by MAESTRO `validation` (`46`) and `test` (`74`) audio (~9.3 hours total across 10 composers). These recordings were **never seen** during `v0.4.0` audio training (which trains on MAESTRO `train`).
- **Note-level evaluation subset:** The **81** held-out performances with `robust_note_alignment == 1.0` in `(n)ASAP` `metadata.csv` (so noisy alignments do not pollute quantization, staff, spelling, voice, or MUSTER-proxy metrics; beat/downbeat/metre/key metrics are aggregated over all `120` pieces).
- **Mean symbolic scorer runtime:** `0.18 s` per full piece on CPU (for ~4.7 min average piece duration).
- **Unit & regression tests:** `python -m pytest scorer/tests/test_scorer.py` — `13/13` passing.

---

## 2. Corrections & Findings Against the Scoping Brief

1. **`(n)ASAP` v2.1 counts (`CPJKU/asap-dataset`):** Actual repository contains **1,066** performances (brief: 1,068; README table: 1,067), **222** unique `(composer, title)` pieces (**242** unique `xml_score.musicxml` files due to repeat variants), and **519** MAESTRO-backed audio performances (`399 train`, `46 validation`, `74 test`; `0` missing in local `maestro-v3.0.0`). License verified as **CC BY-NC-SA 4.0** (`LICENSE.md`).
2. **`v0.3.0` vs `v0.4.0`:** Current `audio-to-midi` `main` (`be52e23`) is **`v0.4.0`** (stereo `[2, 80000]`), whereas `v0.3.0` was mono. The brief described `v0.4.0`'s stereo window while citing `v0.3.0`; per owner confirmation, Milestone 1 evaluates `v0.4.0`.
3. **Decoder `pedal_extend_threshold`:** `DecodeConfig::default()` in `rust-plugins/src/common.rs` sets `pedal_extend_threshold: Some(0.6)`. Matching the brief's note that the iOS app disables this extension, we ran the Rust decoder with `pedal_extend_threshold=None`.
4. **`(n)ASAP` cut-audio padding quirk:** `initialize_dataset.py` prepends a fixed `0.5 s` silence pad whenever `start > 0`. That matches 111/114 cut pieces to `<1 ms`, but three legacy validation performances (`Bach/Fugue/bwv_883/{Herbert02,KaiRuiR03,Khmara04}.mid`) have `1.14–1.84 s` leading offsets instead of `0.5 s`. `scorer/asap_loader.py` auto-aligns cut padding against the first matching pitch in the source MAESTRO MIDI, bringing `v0.4.0` transcription alignment to **98.97% mean / 99.29% median Note Onset F1** (`min = 95.76%` across all 120 pieces).
5. **MUSTER metric note:** `scorer/muster.py` implements an aligned-note Python **MUSTER-proxy** (`e_missing`, `e_extra`, `e_onset` including chord-breaking checks, `e_offset`, `e_hand`, `e_voice`, `scale_err`, `mean_er`) rather than the external Nakamura C++ edit-distance binary, and is labeled `MUSTER-proxy MeanER` throughout.

---

## 3. Main Results: Clean Performance MIDI vs `v0.4.0` Audio Transcriber

### 3.1 Overall Aggregation (`N = 120` beat/metre/key; `N = 81` robust-aligned note metrics)

| Metric | `clean_midi` | `v040_audio` | Delta (`v040 - clean`) |
|---|---:|---:|---:|
| Audio Note Onset F1 (vs clean MIDI) | 100.0% | **98.97%** | -1.03 pp |
| **Beat F1** (±70 ms, `mir_eval`) | 43.9% | **45.1%** | +1.2 pp |
| Beat CMLt / AMLt | 16.1% / 34.8% | **17.5% / 36.1%** | +1.3 / +1.2 pp |
| **Downbeat F1** (±70 ms, `mir_eval`) | 22.8% | **22.8%** | -0.1 pp |
| Time Signature Exact / Beats-per-Bar Match | 36.7% / 40.8% | **33.3% / 37.5%** | -3.3 / -3.3 pp |
| Key Signature Exact / Within ±1 Fifth | 89.2% / 92.5% | **86.7% / 90.8%** | -2.5 / -1.7 pp |
| **Quantised Onset Sub-beat Acc** (±1/16 beat) | 33.8% | **35.2%** | +1.4 pp |
| Quantised Onset IOI Acc (scale-inv) | 84.6% | **85.1%** | +0.5 pp |
| **Quantised Duration Acc (Strict)** | 48.0% | **48.6%** | +0.7 pp |
| Quantised Duration Acc (Scale-inv) | 60.2% | **64.1%** | +3.9 pp |
| Duration Acc: Dry vs Under-Pedal (Strict) | 49.8% / 45.6% | **49.5% / 47.1%** | -0.3 / +1.5 pp |
| **Staff Accuracy** (LH / RH) | 90.0% | **90.0%** | -0.02 pp |
| Pitch Spelling Accuracy (Meredith `ps13`) | 92.2% | **92.3%** | +0.1 pp |
| Within-Staff Voice Consistency | 74.0% | **72.6%** | -1.4 pp |
| **MUSTER-proxy MeanER** (lower is better) | 15.7% | **15.2%** | -0.4 pp |
| — `E_m` / `E_e` / `E_on` / `E_off` / `E_h` / `E_v` | 0.0 / 2.8 / 15.4 / 39.8 / 10.0 / 26.0% | 0.8 / 2.5 / 14.9 / 35.9 / 10.0 / 27.4% | — |
| Tempo-Octave `ScaleErr` (`|log2(scale)|`) | 39.5% | **39.5%** | 0.0 pp |

### 3.2 Breakdown by Tempo Steadiness

Pieces are split using ground-truth inter-beat-interval spread `IQR(IBI) / median(IBI)`:
- **Metronomic** (`< 0.10`, `N = 46`, note `N = 40`): predominantly Bach preludes/fugues, steady Beethoven/Chopin etudes.
- **Moderate** (`0.10–0.20`, `N = 37`, note `N = 19`): Classical sonatas, Schubert, Haydn.
- **Rubato** (`≥ 0.20`, `N = 37`, note `N = 22`): Chopin, Liszt, Balakirev, expressive Beethoven slow movements.

| Input | Steadiness | N (note N) | Beat F1 | Downbeat F1 | Onset Sub-beat | Dur (Strict) | Dur Dry | Dur Pedal | Staff | MUSTER-proxy MeanER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean_midi` | metronomic | 46 (40) | **53.1%** | **31.8%** | 40.5% | 47.3% | 47.1% | 45.0% | 91.0% | 13.3% |
| `clean_midi` | moderate | 37 (19) | 42.7% | 21.6% | 24.8% | 43.0% | 43.7% | 39.8% | 89.0% | 18.0% |
| `clean_midi` | rubato | 37 (22) | **33.7%** | **12.7%** | 29.4% | 53.5% | 59.9% | 51.4% | 89.1% | 18.1% |
| `v040_audio` | metronomic | 46 (40) | **55.4%** | **33.2%** | 43.9% | 48.1% | 48.1% | 45.2% | 91.0% | 13.0% |
| `v040_audio` | moderate | 37 (19) | 43.2% | 19.6% | 23.7% | 41.6% | 42.2% | 42.2% | 89.0% | 17.5% |
| `v040_audio` | rubato | 37 (22) | **34.3%** | **13.0%** | 29.3% | 55.8% | 58.3% | 54.5% | 89.0% | 17.4% |

### 3.3 Oracle Beat-Grid Ablation (Isolating Upstream Beat Errors vs Downstream Rules)

Replacing only Stage 1 (`estimate_beats_and_metre`) with the ground-truth `(n)ASAP` beat grid while keeping all downstream rule stages unchanged (`N = 81` robust-aligned pieces):

| Configuration | Onset Sub-beat | Onset IOI | Dur (Strict) | Dur (Scale-inv) | Dur Dry | Dur Pedal | Staff | Spelling | Voice | MUSTER-proxy MeanER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Estimated beats (`clean_midi`) | 33.8% | 84.6% | 48.0% | 60.2% | 49.8% | 45.6% | 90.0% | 92.2% | 74.0% | 15.7% |
| Estimated beats (`v040_audio`) | 35.2% | 85.1% | 48.6% | 64.1% | 49.5% | 47.1% | 90.0% | 92.3% | 72.6% | 15.2% |
| **Oracle beats (`clean_midi`)** | **82.7%** (+48.9 pp) | **93.0%** | **65.0%** (+17.0 pp) | **65.2%** | **70.4%** | 58.9% | 90.0% | 92.2% | 74.3% | **13.4%** |
| **Oracle beats (`v040_audio`)** | **82.7%** (+47.5 pp) | **93.5%** | **71.4%** (+22.7 pp) | **71.3%** | 68.8% | **71.3%** | 90.0% | 92.3% | 73.3% | **12.5%** |

---

## 4. Key Takeaways: Where Rules Work and Where They Break

### What the clean-MIDI vs `v0.4.0` gap actually shows
- On concert-piano MAESTRO recordings, `v0.4.0` is so accurate (**98.97% Note Onset F1**, only `0.78%` missed notes) that the end-to-end scoring gap between `clean_midi` and `v040_audio` is **small** (`-0.02 pp` on staff, `+0.1 pp` on spelling, `-0.05 pp` on downbeat F1, `-2.5 pp` on key exact, `-3.3 pp` on TS exact).
- **Important nuance on durations:** On `v040_audio`, our sustain-pedal-aware same-staff IOI heuristic actually scored **higher** than `clean_midi` under pedal (`71.3%` vs `58.9%` on oracle beats; `64.1%` vs `60.2%` overall scale-inv) because `v0.4.0`'s sustain-extended offsets consistently trigger the same-staff IOI rule, recovering legato written durations that detached key-held MIDI releases under-estimate. On dry passages (`oracle_clean_midi` `70.4%` vs `oracle_v040_audio` `68.8%`), raw key-held MIDI is slightly better.
- **Caveat for real-world phone recordings:** MAESTRO audio is studio/concert quality (`99%` onset F1). On reverberant iPhone recordings (~`97–98%` onset F1 with occasional split/ghost notes), rule-based beat tracking is brittle to small perturbations (even on clean MAESTRO, a single tempo-octave flip can swing a piece's Beat F1 by 40+ pp).

### Where rules fail (ranked by severity)
1. **Beat, downbeat, and metre tracking (catastrophic bottleneck):**
   - `Beat F1` is only `45.1%` overall (`55.4%` metronomic, `34.3%` rubato) and `Downbeat F1` is `22.8%` (`33.2%` metronomic, `13.0%` rubato).
   - **Two distinct failure modes:**
     - **Tempo-octave ambiguity (`ScaleErr = 39.5%`):** Nearly 40% of pieces lock onto `2×` or `0.5×` the written beat level (`CMLt = 17.5%` vs `AMLt = 36.1%`), immediately wrecking strict note values and bar lengths even on metronomic Bach.
     - **Rubato drift & phrase-level bar boundaries:** Local autocorrelation + Ellis DP cannot track dramatic expressive slowdowns/fermatas in Chopin/Liszt/Balakirev (`rubato Downbeat F1 = 13.0%`), and simple bass/accent rules miss compound/less-common metres (`12/16`, `2/2`, `3/8`) and `2/4` vs `4/4` distinctions (`TS Exact = 33.3%`).
   - **Cascade impact:** The oracle ablation proves that **+47.5 pp** of onset sub-beat error (`35.2% -> 82.7%`) and **+22.7 pp** of strict duration error (`48.6% -> 71.4%`) are purely downstream collateral damage from bad beats.
2. **Written note values & within-staff voices (secondary bottleneck):**
   - Even with **perfect oracle beats**, strict duration accuracy plateaus at **65–71%** (`E_off ≈ 29–35%`), because rules cannot reliably tell whether a note under pedal (or in a polyphonic texture) was written as a held half-note melody over moving 8th-note inner voices versus detached 8th notes.
   - Within-staff voice consistency plateaus at **73–74%** even on oracle beats (multi-voice Bach fugues and inner Romantic melodies).
3. **Where rules are ALREADY good enough (no immediate need for ML):**
   - **Staff split (Viterbi DP):** **90.0%** accuracy on both `clean_midi` and `v040_audio` (`91.0%` metronomic, `89.0%` rubato). Only hand-crossings and shared inner voices remain.
   - **Pitch spelling (Meredith `ps13`):** **92.2–92.3%** exact `(step, alter)` accuracy.
   - **Key signature (Temperley profiles):** **86.7–89.2%** exact fifths (**90.8–92.5%** within ±1 fifth).
   - **MusicXML engraving:** All exported scores pass `partitura` + `music21` round-trip parsing with exact bar durations, balanced ties, and balanced pedal start/stop markings.

---

## 5. Five Example MusicXML Files (Ready for MuseScore)

All 10 files (5 pairs: `clean_midi` and `v040_audio`) are saved in `scorer/results/milestone1/examples/` and passed `validate_musicxml` (`partitura` + `music21` + balanced ties + balanced pedals):

| Category | Piece (`(n)ASAP`) | Steadiness (IQR) | `v040_audio` Beat F1 | `v040_audio` DB F1 | Pred / Ref TS | Staff | MUSTER-proxy MeanER | Notes |
|---|---|---:|---:|---:|---|---:|---:|---|
| **Good (metronomic)** | `Bach/Prelude/bwv_868/GonzalezJ05M` | metronomic (0.038) | **99.3%** | **100.0%** | `4/4` / `4/4` | 91.2% | **7.9%** | Clean, sight-readable bar lines, beats, key, and staves |
| **Good (classical)** | `Chopin/Etudes_op_10/5/LiA03M` | metronomic (0.096) | **76.7%** | 35.1% | `4/4` / `2/4` | 94.5% | 11.9% | Good pulse & staves; grouped 2× bars (`4/4` vs `2/4`) |
| **Typical (median)** | `Bach/Prelude/bwv_858/VuV01M` | metronomic (0.052) | 28.4% | 24.1% | `3/4` / `12/16` | 95.3% | 7.3% | High staff/IOI quality, but compound `12/16` metre missed |
| **Typical (rubato)** | `Balakirev/Islamey/Yi04M` | rubato (0.262) | 28.6% | 13.2% | `4/4` / `12/16` | 88.2% | 14.8% | Virtuosic rubato + `12/16`; beat grid drifts across tempo changes |
| **Bad (failure)** | `Chopin/Etudes_op_10/12/HuNY03M` | rubato (0.333) | 23.0% | 5.6% | `4/4` / `4/4` | 92.7% | 13.4% | Heavy rubato + storming LH 16ths cause bar-line drift despite right TS |

---

## 6. Recommendation for Milestone 2 (Learned Symbolic Scorer in Flax NNX)

Per owner preference, build the Milestone 2 symbolic transformer in **Flax NNX** (not Equinox), targeting the exact steps Milestone 1 proved to be weak:

1. **Priority 1 — Beat, Downbeat, Beat-Level & Metre Heads (highest ROI):**
   - Train a compact bidirectional NNX transformer (~1M params, 4–6 layers, `d=128`) over note + regularly spaced time tokens (carrying pitch, IOI, sounding duration, velocity, and pedal state) to predict per-token **beat probability, downbeat probability, local metrical level, and metre class**.
   - Keep deterministic bar-length / phase decoding on top of the learned probabilities. Moving Beat F1 from `45%` → `85%+` and Downbeat F1 from `23%` → `75%+` immediately unlocks the **+47.5 pp** onset sub-beat and **+22.7 pp** duration gains demonstrated by the oracle ablation.
2. **Priority 2 — Written Note-Value (Duration) & Voice/Staff Refinement Heads:**
   - Add per-note heads for **written duration class** (solving the remaining ~29% duration error under sustain pedal and polyphony) and **staff + voice-link prediction** (pushing staff from `90%` → `96%+` on crossing hands and voices from `73%` → `90%+`).
3. **Keep Deterministic / Rule-Based (do NOT spend model capacity here yet):**
   - Key signature (`89%`), Meredith `ps13` pitch spelling (`92%`), rests/ties/beaming, pedal line simplification, and MusicXML engraving.
4. **Before training a model intended to ship:** Resolve the open licensing question with the owner — whether training must use only cleared/synthetic score-to-performance pairs (e.g., filtered CC BY 4.0 PDMX + expressive performance synthesis + frozen `v0.4.0` audio/phone-mic augmentation), keeping CC BY-NC-SA 4.0 `(n)ASAP` strictly for evaluation.
