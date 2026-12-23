# Multi-Genre Solo-Piano Corpus — Provenance, Licenses & Dev Hygiene Ledger

Frozen dev ID manifest: [`dev_splits_v1_ids.json`](dev_splits_v1_ids.json) (`1,473` clean dev items: `carve80=909`, `pop909_dev=90`, `jtd_dev_strict=84`, `gqp_val=390`)  
Upstream dev manifest SHA-256 (`multigenre_dev_v1_manifest.json`): `90756766a8875aba0cc6d393b0b616922273d991a397d7aa8385e136db4df351`  
No raw audio, MIDI, copyrighted score content, local machine paths, or sealed holdout IDs/hashes are stored in this repository.

---

## 1. Licensing Posture

This project is open-source and non-commercial. Non-commercial research licenses (`CC BY-NC`, `CC BY-NC-SA`) are therefore permitted alongside permissive licenses (`MIT`, `CC0`, Public Domain), with two standing obligations:
1. Keep clear source attribution, version/commit/DOI pins, and SHA-256 checksums for every ingested public upstream file.
2. Note that **`CC BY-NC-SA` share-alike obligations likely extend to trained model weights** (and derivative datasets/annotations). Keep trained model releases and associated code open-source and non-commercial accordingly.

---

## 2. Dataset Provenance & Rights Ledger

| Dataset | Upstream URL & Version / Commit / DOI | Public Archive / File SHA-256 | Verified License | Size / Counts | Hygiene & Role |
|---|---|---|---|---|---|
| **POP909-Dataset** | `https://github.com/music-x-lab/POP909-Dataset` @ `d83e6edba6872a704f5d3b8b32f5cb540088dae6` (ISMIR 2020, arXiv:2008.07142) | Git clone + `POP909.zip` in repo | **MIT** (repo code/metadata; underlying pop songs remain third-party compositions, non-commercial research use) | `153M` unpacked; `909/909` songs (`0` err), `462` unique artists | `13` sequenced flagged; `2` conservative `carve80` 8-gram flags (`0` single-val `>= 16`). Split: `pop909_dev=90` (`33` artists), `pop909_train=804`. Straight click-track pop beat/downbeat source (see caveat in §3.2). |
| **Jazz-Trio-Database (JTD v0.2)** | `https://github.com/HuwCheston/Jazz-Trio-Database` @ `d492e82de470c48e0d8697f3c4d33fe0ecc58409`, release `v02-zenodo` (TISMIR 2024, `doi:10.5334/tismir.186`) | `jazz-trio-database-v02.zip`: `42c3df0700e0cd6e73231b9ed111283600750305e2e9cf451f80664d1ec90025` | **MIT** (annotations & separated piano MIDI; gated YouTube/Zenodo audio **not** downloaded) | `23M` zip; `1,294/1,294` tracks (`0` err), `34` unique pianists, `488` manual first downbeat | `1,269` strict hygiene pass; `4` anti-leakage guard hits (`1` keyword hit quarantined + `3` aggregate 8-gram FPs). Split: `jtd_dev_strict=84` (`3` pianists: Junior Mance `41`, Wynton Kelly `31`, Stanley Cowell `12`; `27` manual first downbeat), `jtd_train_strict=1,185`. Real swung-jazz beat/downbeat source. |
| **PDMX** | `PDMX.csv` (deduplicated, `license_conflict=False` rows only) | Exclusion manifest SHA-256: `a5a2f0cb6da2699fca09b4e501d528e4b0b3e199c0725728e3274162ff2aee5d` | **PD / CC0 / license-clean** (`license_conflict=False` rows only) | Baseline cache: `24,142` (`23,886` after `256` excl). Unseen strict: `1,031` unique (`blues:15, folk:566, jazz:51, pop:98, ragtime_stride:36, rock:103, soundtrack:257`). Unseen relaxed-lyrics: `486` unique. | Union of `256` exclusion IDs + `guard_dropped=2`. Disjoint `pdmx_unseen_dev=210`, `810` unseen strict train candidates. Parsed-note 8-gram + keyword guard scan required at ingestion. |
| **OpenEWLD** | `https://github.com/00sapo/OpenEWLD` @ `ec03cbd809ca5296ee708591b970d0423dcbe31c` (`doi:10.5281/zenodo.4332855`) | Git clone | **MIT** / Public Domain lead sheets | `13M`; `502` MusicXML `.mxl` lead sheets | Ancillary chord/melody reference for future symbolic rhythm/lead-sheet work. |
| **PiJAMA** | Zenodo record `8354955` | `pijama_midi_kong.zip`: `a4b3c120ab388de6ed40a53e0bcd57d28c4cd8ce61768b5dc2224ba523160cad`<br>`pijama_midi_hawthorne.zip`: `7174d93a594449e66d737b32506e30e1765cc55957ca0cd82c931a6e605e5e20` | **CC BY-NC 4.0** | `35M` + `23M` zips; `2,777` Kong + `2,777` Hawthorne solo jazz piano MIDIs | Unlabeled (no beat/downbeat GT). Optional self-training / unlabeled evaluation. |
| **EMOPIA v2.2** | `https://github.com/annahung31/EMOPIA` @ `8905a168d5aefdb03d8f7cadf6d20f2fee80d810` + Zenodo record `5257995` | `EMOPIA_2.2.zip`: `ec6debc927679c844f9d6084755cc5340371a94bcc7` | Repo code: **MIT**; Dataset: **CC BY-NC-SA 4.0** | `31M` zip; `1,071` MIDIs (`387` unique songs in `label.csv`) | Unlabeled for beat/downbeat. Optional self-training. |
| **JAZZVAR** | Zenodo record `11264676` (`doi:10.5281/zenodo.11264676`) | `JAZZVAR_DATASET.zip`: `65779c3540ec049e29e299912e8a26c038bc3216fabc4d727ec6c123b0dc013c` | **CC BY-NC-SA 2.0** *(verified directly from Zenodo API metadata)* | `9.3M` zip; `14,140` 4-bar solo jazz MIDIs (incl. key transpositions) | Short 4-bar variation pairs; ancillary reference for rhythm patterns only. |
| **Gangqinpu v1.0.0** | `https://huggingface.co/datasets/Wayne42/gangqinpu` (`arXiv:2610.34694`, rev `a9a5c401741017241374a295de754c1b0554da01`) | `677 MB` structured shards (`originals/*.parquet` skipped); upstream `SHA256SUMS` verified (see §3.4) | **CC BY-NC-SA 4.0** (share-alike applies to dataset & likely derivative weights; underlying third-party works excluded from license grant) | `18,786` pairs (`17,773` train / `499` val / `514` test); `15,501` strict hygiene pass; `287` quarantined (`90` `group_id` / `136` `score_group_id`) | Train strict-pass (`14,685`, non-quarantined): `2,859` `human_like`, `1,951` `borderline`, `9,875` `rendered_like`. Clean official `val` eval pickle: `390` items (`336` `score_group_id`s), SHA-256 `7d8741379859e09df217cc5ab68337a7392b88f7f90c52248b6d11e5dcfaecfc`. |

Sealed holdout splits and official test shards are strictly excluded from all loaders, manifests, and diagnostics in `scorer/m2/corpora/` and `scorer/m2/manifests/`.

---

## 3. Hygiene & Anti-Leakage Findings

### 3.1 Anti-Leakage Guards
- **Fail-closed path guards:** `scorer/m2/corpora/pop909_jtd.py` (`assert_safe_corpus_path`) blocks any path matching prohibited sealed-holdout substrings, and `scorer/m2/corpora/gangqinpu.py` additionally rejects non-`train` parquet shards during train-cache construction.
- **Keyword & pitch-interval 8-gram guards:** Conservative keyword guards quarantined `1` track from `JTD v0.2` and dropped `2` rows from the unseen `PDMX.csv` pool. Rare pitch-interval 8-gram scanning against `carve80` flagged `5` aggregate collisions (`2` in `POP909`, `3` in `JTD v0.2`, all with `max_single_val_hits <= 11`, `0` single-val `>= 16`); all `5` are conservatively excluded from both dev and train splits.
- **Disjointness verified:** Zero artist overlap between `pop909_dev` (`33` artists) and `pop909_train`; zero pianist overlap between `jtd_dev_strict` (`3` pianists) and `jtd_train_strict`; zero `group_id` or `score_group_id` overlap between `gqp_val` and Gangqinpu train caches.
- **Dev cohort counts (`dev_splits_v1_ids.json`, `1,473` total):**
  - `carve80`: `909` items (`80` legacy `g80` groups, `104` canonical `work_clean` works; `asap_clean=86`, `asap_audio_v050=33`, `external_real=790`)
  - `pop909_dev`: `90` items (`33` artists, `24` `octave_ambig_flag`)
  - `jtd_dev_strict`: `84` items (`3` pianists, `27` `has_manual_first_downbeat`, `16` `octave_ambig_flag`)
  - `gqp_val`: `390` items (`336` `score_group_id`s, `307` `group_id`s; `human_like=83`, `borderline=44`, `rendered_like=263`)

### 3.2 `POP909` Timing & Metre Caveat
- **`POP909` `NNN.mid` is click-track quantized:**
  - `IBI_cv p10/50/90 = [0.0, 0.0, 0.0173]`, `swing p10/50/90 = [0.5001, 0.5005, 0.501]` (`6.71% >= 0.56`), `vel_std p10/50/90 = [6.1, 14.01, 20.94]`.
  - Median note-to-16th-grid offset across 30 `pop909_dev` songs is **`0.36 ms`** (`p10/50/90 = [0.07, 0.36, 0.66] ms`).
  - `28/30` dev songs include real CC64 sustain pedal events; tracks are `MELODY`, `BRIDGE`, `PIANO`.
  - **Training implication:** Apply gentle rubato/tempo-curve jitter + preserve expressive classical rubato replay; interpret `pop909_dev` as **click-track pop**, not rubato pop.
- **Metre schema:** `index.xlsx` stores `(num_beats_per_measure, num_quavers_per_beat)` rather than written TS (`has_label_written_ts=False`). `beat_midi.txt` marks downbeats every `4` (`880` songs) or `6` (`29` songs) beats.
- **`n_octave_ambig = 282` (`24` in `pop909_dev`, `<68` or `>190` BPM):** Mask octave losses / hard negatives during training.

### 3.3 `JTD v0.2` Quality & Groove Profile
- Genuine expressive live/studio jazz piano trio recordings (`30/30` dev tracks have CC64 pedal events, `0` sequenced flagged).
- `IBI_cv p10/50/90 = [0.0244, 0.0353, 0.0511]`, `vel_std = [10.94, 13.47, 16.56]`.
- `bleed_frac_proxy p50/90 = [0.0, 0.001]`; train cache drops bleed transients (`velocity < 20`, `duration < 30 ms`) and records inactive/tacet bar intervals.
- `BPM p10/50/90 = [130.4, 193.5, 260.9]` (`FAST/MID/SLOW = 77.98% / 22.02% / 0.0%`).
- **`swing_ratio_est p10/50/90 = [0.5357, 0.605, 0.6804]`**, with **`77.75% >= 0.56`**.
- `ts_meta_counts = {'4': 1204, '3': 90}` (`has_label_written_ts=False`, `has_label_m2_score=False`).
- `jtd_dev_strict` (`84` tracks): `27` `manual_first_downbeat`, `79` `4/4` / `5` `3/4`, `72` `swing >= 0.56`, `16` `octave_ambig` (`<70` or `>240` BPM).

### 3.4 `Gangqinpu v1.0.0` Public Dev/Train File SHA-256 Pins & Timing Tiers
*(Non-sealed metadata, train, and official validation shards only; the official Gangqinpu test shard is sealed and excluded from dev loaders and manifests.)*
- `BUILD_INFO.json`: `ba7316c77b07949fa79b7226ef98393f8e8d8403841825e43812c59682fbbf6b`
- `build_report.json`: `db6f67477bc78bd45356964740789e16eca19fa42f14a3a51f4356c679bee69c`
- `validation.json`: `5f65965686ea606fff955015d1ac72d12f20fac92eee959e5ceca475bc05814c`
- `gangqinpu_meta_v1.0.0.csv`: `7b93798d2e7ecf9a8ca874f16af7b19b51491770c67dd11ce0252b714159f442`
- `metadata/asap_train.parquet`: `738d4fe8d1cc0b11ea11dc7f4635c1dab80be9979cb96eadc8bb0e5c493d4bff`
- `metadata/asap_validation.parquet`: `eb9050a2ba30bbf08a44f4bfac937680f12d3ad4e2dfc46bf747d866eef968c2`
- `data/train-00000-of-00002.parquet`: `fe60ab8ee18eaeb290bc1660cb81cb0f3ccc7969ca572df7eebde123e3488a05`
- `data/train-00001-of-00002.parquet`: `7034b0e9cf1c34de22bdd1d5a9e082e94412c51a49fee4b940867ee80c4b1fcc`
- `data/validation-00000-of-00001.parquet`: `dfea575e0e1c590d8031fdfbf64c06ba7e9d45b62ffd537cf3fa4d294cb81e04`
- Derived `gangqinpu_val_eval_v1.pkl` (`390` clean official `val` items): `7d8741379859e09df217cc5ab68337a7392b88f7f90c52248b6d11e5dcfaecfc`

Anti-leakage & human-vs-rendered stratification:
- Group-level propagation against `carve80` ASAP metadata + rare pitch-interval 8-grams quarantined `287` rows (`90` `group_id`s, `136` `score_group_id`s). Zero quarantined groups remain in Gangqinpu train caches or `gqp_val`.
- Chord-timing stratification separates expressive `human_like` performances (`train=2,859`, `val=83`) from `borderline` (`train=1,951`, `val=44`) and tight-chord MIDI-`rendered_like` items (`train=9,875`, `val=263`).
- `Gangqinpu` `train` `jazz+blues` strict-pass with `swing >= 0.56` = `102` (`85` jazz + `17` blues), motivating real swung jazz data (`JTD v0.2`) and future swing-aware symbolic augmentation.
