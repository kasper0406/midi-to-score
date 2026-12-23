"""Unit tests for Bet A real external aligned data engine (`scorer/m2/external_corpus.py`)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from scorer.m2.beat_metre_nnx import _align_predicted_grid_targets, _build_augmented_bm_example
from scorer.m2.external_corpus import (
    ExternalAntiLeakageGate,
    ScoreMeasureGrid,
    UnfoldedScoreGrid,
    _finalize_beats_with_confidence_mask,
    align_score_to_performance_jump_hmm,
    compute_interval_minhash,
    extract_interval_7gram_hashes,
    load_external_asap_pieces,
    load_external_cached_pieces,
    minhash_jaccard,
    resolve_verified_external_shards,
    serialize_asap_piece,
)
from scorer.m2.features import build_model1_targets
from scorer.m2.pdmx_filter import (
    AntiLeakageGate,
    compute_protected_works_fingerprint,
    extract_interval_8grams,
)
from scorer.m2.synth import ScoreNote
from scorer.m2.train_model1 import CachedPieceData, sample_training_batch
from scorer.m2.train_model2 import build_oracle_beatgrid_v2, compute_piece_ref_pulses
from scorer.types import NoteEvent, PedalInterval, ScoreNoteRef, TimeSignature


def _make_distinctive_melody(
    n_bars: int = 16,
    seed: int = 101,
    base_pitch: int = 60,
) -> Tuple[UnfoldedScoreGrid, List[ScoreNote]]:
    """Build a synthetic 4/4 score grid with rich non-degenerate chromatic intervals."""
    rng = np.random.default_rng(seed)
    measures: List[ScoreMeasureGrid] = []
    beat_qs: List[float] = []
    beat_is_db: List[bool] = []
    beat_m_idx: List[int] = []
    beat_ts: List[Tuple[int, int, int]] = []
    score_notes: List[ScoreNoteRef] = []
    fp_notes: List[ScoreNote] = []

    step_tbl = [
        ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
        ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
    ]
    nid = 0
    for m in range(n_bars):
        m_start = float(m * 4)
        measures.append(ScoreMeasureGrid(m, m_start, m_start + 4.0, 4, 4, 4, 1.0, False))
        for b in range(4):
            bq = m_start + float(b)
            beat_qs.append(bq)
            beat_is_db.append(b == 0)
            beat_m_idx.append(m)
            beat_ts.append((4, 4, 4))
            for sub in (0.0, 0.5):
                q = bq + sub
                rh = int(np.clip(base_pitch + int(rng.integers(0, 22)), 48, 88))
                lh = int(np.clip(base_pitch - 12 - int(rng.integers(0, 14)), 30, 58))
                for p, staff in ((rh, 1), (lh, 2)):
                    st, al = step_tbl[p % 12]
                    octv = (p // 12) - 1
                    score_notes.append(
                        ScoreNoteRef(
                            score_id=f"s{nid}",
                            pitch=p,
                            onset_beat=q,
                            duration_beat=0.5,
                            onset_quarter=q,
                            duration_quarter=0.5,
                            staff=staff,
                            voice=staff,
                            step=st,
                            alter=al,
                            octave=octv,
                            is_downbeat=(b == 0 and sub == 0.0),
                        )
                    )
                    fp_notes.append(ScoreNote(onset_q=q, dur_q=0.5, pitch=p, staff=staff, voice=staff))
                    nid += 1

    grid = UnfoldedScoreGrid(
        measures=measures,
        beat_qs=np.asarray(beat_qs, dtype=np.float64),
        beat_is_db=np.asarray(beat_is_db, dtype=bool),
        beat_measure_idx=np.asarray(beat_m_idx, dtype=np.int32),
        beat_ts=beat_ts,
        key_signatures_q=[(0.0, 0)],
        score_notes=score_notes,
        fingerprint_notes=fp_notes,
        repeat_jumps=[(n_bars // 2 - 1, 0)],
    )
    return grid, fp_notes


def _render_measures_sequence(
    grid: UnfoldedScoreGrid,
    measure_seq: List[int],
    *,
    q_to_sec: float = 0.5,
    t_offset: float = 0.2,
    rubato_amp: float = 0.0,
) -> Tuple[List[NoteEvent], np.ndarray]:
    """Render an arbitrary sequence of measures (with repeats or skips) and exact expected pulse indices."""
    notes: List[NoteEvent] = []
    expected_pulses: List[float] = []
    beat_cursor = 0.0
    nid = 0
    for m_i in measure_seq:
        m = grid.measures[m_i]
        m_notes = [sn for sn in grid.score_notes if m.start_q - 1e-4 <= sn.onset_quarter < m.end_q - 1e-4]
        for sn in m_notes:
            rel_q = sn.onset_quarter - m.start_q
            abs_q = beat_cursor + rel_q
            warp = rubato_amp * float(np.sin(0.25 * abs_q))
            on_t = t_offset + abs_q * q_to_sec + warp
            off_t = on_t + max(0.05, sn.duration_quarter * q_to_sec * 0.9)
            notes.append(NoteEvent(on_t, off_t, sn.pitch, 72, f"p{nid}"))
            expected_pulses.append(abs_q)
            nid += 1
        beat_cursor += (m.end_q - m.start_q)

    order = sorted(range(len(notes)), key=lambda i: (notes[i].onset_sec, notes[i].pitch, notes[i].note_id))
    return [notes[i] for i in order], np.asarray([expected_pulses[i] for i in order], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Anti-Leakage Gate Tests (Exact Self-Match + 8-gram + MinHash + Full Containment)
# ---------------------------------------------------------------------------


def test_anti_leakage_metadata_self_match_transposition_and_full_containment() -> None:
    _, prot_notes = _make_distinctive_melody(n_bars=12, seed=7, base_pitch=60)
    _, other_notes = _make_distinctive_melody(n_bars=12, seed=999, base_pitch=62)

    # Include the 4 Chopin manifest names that lack underscore-free alias tokens
    prot_works = [
        {"work_idx": 0, "canonical_work_id": "beethoven::piano_sonatas_21-3", "composer": "Beethoven", "title": "Piano_Sonatas_21-3"},
        {"work_idx": 1, "canonical_work_id": "chopin::polonaises_53", "composer": "Chopin", "title": "Polonaises_53"},
        {"work_idx": 2, "canonical_work_id": "chopin::scherzos_20", "composer": "Chopin", "title": "Scherzos_20"},
        {"work_idx": 3, "canonical_work_id": "chopin::ballades_1", "composer": "Chopin", "title": "Ballades_1"},
        {"work_idx": 4, "canonical_work_id": "chopin::scherzos_31", "composer": "Chopin", "title": "Scherzos_31"},
    ]
    ref_index = {}
    for s_id, pos, gbytes in extract_interval_8grams(prot_notes):
        ref_index.setdefault((s_id, gbytes), []).append((0, pos))

    base_gate = AntiLeakageGate(protected_works=prot_works, ref_index=ref_index)
    mh_sig = compute_interval_minhash(prot_notes)
    assert mh_sig is not None
    prot_hashes = extract_interval_7gram_hashes(prot_notes)

    # Add 4 decoy works ahead of the target so containment MUST scan ALL protected works (not just top-3 Jaccard!)
    ref_mhs = []
    for decoy_idx in range(4):
        _, dn = _make_distinctive_melody(n_bars=10, seed=500 + decoy_idx, base_pitch=60)
        ref_mhs.append((f"decoy::work_{decoy_idx}", compute_interval_minhash(dn), extract_interval_7gram_hashes(dn)))
    # Long protected work containing prot_notes as a small excerpt
    _, long_pad = _make_distinctive_melody(n_bars=80, seed=777, base_pitch=60)
    long_combined = list(prot_notes) + [
        ScoreNote(n.onset_q + 60.0, n.dur_q, n.pitch, n.staff, n.voice) for n in long_pad
    ]
    long_mh = compute_interval_minhash(long_combined)
    long_hashes = extract_interval_7gram_hashes(long_combined)
    ref_mhs.append(("beethoven::piano_sonatas_21-3", long_mh, long_hashes))

    gate = ExternalAntiLeakageGate(base_gate, ref_mhs)

    # Every protected work MUST self-match under its own manifest (composer, title)!
    for w in prot_works:
        hit = gate.check_metadata(w["composer"], w["title"])
        assert hit == w["canonical_work_id"], f"Self-match failed for {w['canonical_work_id']}"

    # Nickname/opus alias & underscore normalization
    blocked, layer, _ = gate.check("Ludwig_van_Beethoven", "Sonata_Op._53_Waldstein", other_notes)
    assert blocked and layer == "layer1_metadata"

    # Layer 2a: Transposed +5 semitones with fake unrelated metadata must be blocked
    transposed_prot = [ScoreNote(n.onset_q, n.dur_q, n.pitch + 5, n.staff, n.voice) for n in prot_notes]
    assert minhash_jaccard(mh_sig, compute_interval_minhash(transposed_prot)) == pytest.approx(1.0)
    blocked_t, layer_t, _ = gate.check("Unknown Composer", "Completely Different Title", transposed_prot)
    assert blocked_t and layer_t == "layer2_8gram"

    # Layer 2b: Short transposed excerpt embedded inside a long protected work (low Jaccard, high containment!)
    excerpt = [ScoreNote(n.onset_q, n.dur_q, n.pitch + 3, n.staff, n.voice) for n in prot_notes if n.onset_q < 16.0]
    gate_mh_only = ExternalAntiLeakageGate(
        AntiLeakageGate(protected_works=prot_works, ref_index={}),
        ref_mhs,
    )
    blocked_mh, layer_mh, detail_mh = gate_mh_only.check("Unknown Composer", "Unrelated Title", excerpt)
    assert blocked_mh and layer_mh == "layer2_minhash" and "minhash" in str(detail_mh)

    # Insufficient evidence must NOT be misclassified as clean
    tiny = [ScoreNote(0.0, 1.0, 60, 1, 1), ScoreNote(1.0, 1.0, 62, 1, 1)]
    blk_tiny, lay_tiny, _ = gate.check("Claude Debussy", "Tiny Fragment", tiny)
    assert blk_tiny and lay_tiny == "insufficient_evidence"

    # Unrelated clean work passes all layers
    blocked_ok, layer_ok, _ = gate.check("Claude Debussy", "Claire de Lune", other_notes)
    assert not blocked_ok and layer_ok is None


# ---------------------------------------------------------------------------
# 2. Jump-HMM Exact Played Beats & Zero-Drift Model 2 Ref Pulses (Repeat & Skip)
# ---------------------------------------------------------------------------


def test_jump_hmm_exact_beats_and_zero_drift_ref_pulses_on_repeat_and_skip() -> None:
    grid, _ = _make_distinctive_melody(n_bars=12, seed=42, base_pitch=60)

    # (a) Standard full performance (12 bars -> 48 beats)
    std_notes, std_exp = _render_measures_sequence(grid, list(range(12)), rubato_amp=0.02)
    piece, qual, err = align_score_to_performance_jump_hmm(
        piece_id="atepp/test_std.mid",
        composer="Test Composer",
        title="Test Piece",
        score_grid=grid,
        perf_notes=std_notes,
        perf_pedals=[PedalInterval(0.5, 2.0, 0.7)],
        corpus_source="atepp",
        license_tag="cc_by",
    )
    assert err is None and piece is not None and qual is not None
    assert len(piece.beats_sec) == 48
    assert qual.anchor_coverage >= 0.90 and qual.note_match_frac >= 0.85

    # (b) Repeat jump: bars 0..5 played TWICE, then bars 6..11 -> 18 bars = EXACTLY 72 beats!
    rep_seq = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    rep_notes, rep_exp = _render_measures_sequence(grid, rep_seq, rubato_amp=0.0)
    rep_piece, _, rep_err = align_score_to_performance_jump_hmm(
        piece_id="atepp/test_repeat.mid",
        composer="Test Composer",
        title="Test Repeat Sonata",
        score_grid=grid,
        perf_notes=rep_notes,
        perf_pedals=[],
        corpus_source="atepp",
        license_tag="cc_by",
    )
    assert rep_err is None and rep_piece is not None
    assert len(rep_piece.beats_sec) == 72, f"Expected exact 72 played beats, got {len(rep_piece.beats_sec)}"
    assert "bR" in rep_piece.beat_types  # Jump boundary masked as bR
    rep_refs = [rep_piece.score_notes.get(rep_piece.perf_to_score_id.get(n.note_id, "")) for n in rep_piece.notes]
    rep_rp, _ = compute_piece_ref_pulses(rep_piece.notes, rep_refs, build_oracle_beatgrid_v2(rep_piece))
    rep_linked = np.asarray([r is not None for r in rep_refs], dtype=bool)
    assert int(np.sum(rep_linked)) >= 150
    # Match trimmed notes back to expected pulses by note_id
    id_to_exp = {n.note_id: float(ep) for n, ep in zip(rep_notes, rep_exp)}
    rep_exp_aligned = np.asarray([id_to_exp[n.note_id] for n in rep_piece.notes], dtype=np.float64)
    assert float(np.max(np.abs(rep_rp[rep_linked] - rep_exp_aligned[rep_linked]))) < 0.05

    # (c) 2-bar skip jump: bars 0..3 then bars 6..11 -> 10 bars = EXACTLY 40 beats!
    skip_seq = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    skip_notes, skip_exp = _render_measures_sequence(grid, skip_seq, rubato_amp=0.0)
    skip_piece, _, skip_err = align_score_to_performance_jump_hmm(
        piece_id="atepp/test_skip.mid",
        composer="Test Composer",
        title="Test Skip Sonata",
        score_grid=grid,
        perf_notes=skip_notes,
        perf_pedals=[],
        corpus_source="atepp",
        license_tag="cc_by",
    )
    assert skip_err is None and skip_piece is not None
    assert len(skip_piece.beats_sec) == 40, f"Expected exact 40 played beats, got {len(skip_piece.beats_sec)}"
    assert "bR" in skip_piece.beat_types
    skip_refs = [skip_piece.score_notes.get(skip_piece.perf_to_score_id.get(n.note_id, "")) for n in skip_piece.notes]
    skip_rp, _ = compute_piece_ref_pulses(skip_piece.notes, skip_refs, build_oracle_beatgrid_v2(skip_piece))
    skip_linked = np.asarray([r is not None for r in skip_refs], dtype=bool)
    assert int(np.sum(skip_linked)) >= 80
    id_to_skip_exp = {n.note_id: float(ep) for n, ep in zip(skip_notes, skip_exp)}
    skip_exp_aligned = np.asarray([id_to_skip_exp[n.note_id] for n in skip_piece.notes], dtype=np.float64)
    assert float(np.max(np.abs(skip_rp[skip_linked] - skip_exp_aligned[skip_linked]))) < 0.05


# ---------------------------------------------------------------------------
# 3. Beat-Level & Interval-Level `"bR"` Masking Across Model 1, BeatMetre, and Model 2
# ---------------------------------------------------------------------------


def test_confidence_masking_br_interval_model1_beat_metre_all_octaves_and_model2() -> None:
    beat_qs = [float(i) for i in range(40)]
    beat_is_db = [(i % 4 == 0) for i in range(40)]
    beat_m_idx = [i // 4 for i in range(40)]
    beat_ts = [(4, 4, 4) for _ in range(40)]
    anchor_qs = np.asarray([float(i) for i in range(40) if not (16 <= i < 24)], dtype=np.float64)
    anchor_ts = anchor_qs * 0.5 + 0.5
    measure_cov = {m: (0.10 if m in (4, 5) else 1.0) for m in range(10)}

    beats_sec, dbs_sec, btypes, tss, qual = _finalize_beats_with_confidence_mask(
        beat_qs, beat_is_db, beat_m_idx, beat_ts, anchor_qs, anchor_ts, measure_cov
    )
    assert len(beats_sec) == 40
    # Structural downbeats are preserved across bR bars (10 downbeats for 10 bars)
    assert len(dbs_sec) == 10
    assert qual.num_br_beats >= 8
    assert all(btypes[i] == "bR" for i in range(16, 24))

    # Model 1: inter-beat frames inside a bR span AND unannotated trailing tail must BOTH be masked!
    num_frames = int((beats_sec[-1] + 5.0) * 50.0)
    m1_tgts = build_model1_targets(num_frames, beats_sec, dbs_sec, btypes, tss)
    mid_br_frame = int(round(0.5 * (beats_sec[19] + beats_sec[20]) * 50.0))
    tail_frame = num_frames - 10
    ok_frame = int(round(beats_sec[4] * 50.0))
    assert m1_tgts["event_mask"][mid_br_frame] == 0.0
    assert m1_tgts["metre_mask"][mid_br_frame // 2] == 0.0
    assert m1_tgts["event_mask"][tail_frame] == 0.0
    assert m1_tgts["event_mask"][ok_frame] == 1.0

    # BeatMetre: ALL-bR reference grid must yield ZERO active octave & metre targets at 0.5x, 1x, AND 2x!
    b_ref = np.arange(40, dtype=np.float64) * 0.5
    all_br = ["bR"] * 40
    for step in (1.0, 0.5, 0.25):  # 0.5x (too slow), 1.0x, 2.0x (too fast)
        est = np.arange(0.0, 19.0, step)
        _, _, _, m_pred, _, o_pred = _align_predicted_grid_targets(
            est, b_ref, [0.0], [(0.0, TimeSignature(4, 4), 4)], ref_beat_types=all_br
        )
        assert float(np.sum(m_pred)) == 0.0
        assert float(np.sum(o_pred)) == 0.0

    # BeatMetre augmented example masks bR beats
    notes = [NoteEvent(b, b + 0.3, 60 + (i % 12), 70, f"n{i}") for i, b in enumerate(beats_sec)]
    bm_ex = _build_augmented_bm_example(
        notes, [], beats_sec, dbs_sec, tss, np.random.default_rng(123), beat_types=btypes, augment=False
    )
    assert bm_ex["metre_mask"][20] == 0.0 and bm_ex["octave_mask"][20] == 0.0
    assert bm_ex["metre_mask"][4] == 1.0 and bm_ex["octave_mask"][4] == 1.0

    # Model 2 oracle grid propagates beat_confidences=0.0 on bR beats!
    from scorer.types import AsapPiece

    dummy_piece = AsapPiece(
        piece_id="ext/test", composer="C", title="T", folder="ext",
        maestro_split=None, maestro_audio_path=None, audio_start_sec=None, audio_end_sec=None,
        audio_padding_sec=0.0, robust_note_alignment=True, score_and_performance_aligned=True,
        notes=notes, pedals=[], beats_sec=beats_sec, downbeats_sec=dbs_sec, beat_types=btypes,
        time_signatures=tss, key_signatures=[(0.0, 0)], ibi_median_sec=0.5, ibi_cv=0.0,
        ibi_iqr_ratio=0.0, local_tempo_jitter=0.0,
    )
    ora_g = build_oracle_beatgrid_v2(dummy_piece)
    assert ora_g.beat_confidences[20] == 0.0
    assert ora_g.beat_confidences[4] == 1.0


# ---------------------------------------------------------------------------
# 4. Split Fingerprint Verification, Pedal Intensity Round-Trip, License Filtering, & Exact Mix
# ---------------------------------------------------------------------------


def test_compiled_loader_fingerprint_pedal_intensity_license_and_exact_mix(tmp_path: Path) -> None:
    grid, _ = _make_distinctive_melody(n_bars=10, seed=11)
    perf_notes, _ = _render_measures_sequence(grid, list(range(10)), q_to_sec=0.5, t_offset=0.2)

    p_ccby, q_ccby, _ = align_score_to_performance_jump_hmm(
        piece_id="atepp/work_a_1.mid",
        composer="Composer A",
        title="Work A",
        score_grid=grid,
        perf_notes=perf_notes,
        perf_pedals=[PedalInterval(0.4, 1.8, 0.65)],
        corpus_source="atepp",
        license_tag="cc_by",
    )
    p_nc, q_nc, _ = align_score_to_performance_jump_hmm(
        piece_id="periscope/work_b_1.mid",
        composer="Composer B",
        title="Work B",
        score_grid=grid,
        perf_notes=perf_notes,
        perf_pedals=[PedalInterval(0.4, 1.8, 0.90)],
        corpus_source="periscope",
        license_tag="nc",
    )
    assert p_ccby is not None and p_nc is not None

    # Create a tiny synthetic ASAP split manifest to test fingerprint binding
    split_manifest = tmp_path / "asap_splits_manifest.json"
    split_manifest.write_text(
        json.dumps({"rows": [{"split": "heldout_eval", "canonical_work_id": "chopin::ballades_1", "source_score_id": "a.xml"}]}),
        encoding="utf-8",
    )
    fp = compute_protected_works_fingerprint(split_manifest)

    cache_dir = tmp_path / "compiled"
    cache_dir.mkdir()
    shard_p = cache_dir / "ext_shard_0000.jsonl.gz"
    with gzip.open(shard_p, "wt", encoding="utf-8") as f:
        f.write(json.dumps(serialize_asap_piece(p_ccby, canonical_wid="composer a::work a", qual=q_ccby)) + "\n")
        f.write(json.dumps(serialize_asap_piece(p_nc, canonical_wid="composer b::work b", qual=q_nc)) + "\n")

    ext_manifest_p = cache_dir / "external_corpus_manifest.json"
    ext_manifest_p.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "shards": ["ext_shard_0000.jsonl.gz"],
                "anti_leakage_audit": {"protected_works_fingerprint": fp},
            }
        ),
        encoding="utf-8",
    )

    # Matching split manifest loads cleanly and preserves pedal intensity!
    ccby_pieces = load_external_asap_pieces(cache_dir, manifest_path=split_manifest, license_filter="cc_by")
    assert len(ccby_pieces) == 1
    assert ccby_pieces[0].license_tag == "cc_by"
    assert ccby_pieces[0].pedals[0].value == pytest.approx(0.65, abs=1e-3)

    # Stale/changed split manifest MUST raise ValueError!
    stale_manifest = tmp_path / "stale_splits.json"
    stale_manifest.write_text(
        json.dumps({"rows": [{"split": "heldout_eval", "canonical_work_id": "liszt::other", "source_score_id": "b.xml"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        resolve_verified_external_shards(cache_dir, manifest_path=stale_manifest)

    # Missing manifest or missing listed shard MUST raise FileNotFoundError!
    ext_manifest_p.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "shards": ["ext_shard_0000.jsonl.gz", "ext_shard_missing.jsonl.gz"],
                "anti_leakage_audit": {"protected_works_fingerprint": fp},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        resolve_verified_external_shards(cache_dir, manifest_path=split_manifest)

    # Restore valid manifest and test Model 1 exact external_mix ratio (even when pdmx/v040/v050/deg are empty!)
    ext_manifest_p.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "shards": ["ext_shard_0000.jsonl.gz"],
                "anti_leakage_audit": {"protected_works_fingerprint": fp},
            }
        ),
        encoding="utf-8",
    )
    cached = load_external_cached_pieces(cache_dir, manifest_path=split_manifest, license_filter="all")
    assert len(cached) == 2 and all(isinstance(c, CachedPieceData) for c in cached)
    pools = {
        "train_clean": cached[:1],
        "train_v050": [],
        "train_v040": [],
        "train_degraded": [],
        "train_external": cached[1:],
    }
    batch = sample_training_batch(
        pools, pdmx_scores=[], batch_size=4, rng=np.random.default_rng(7),
        mix_weights=(0.45, 0.25, 0.23, 0.07, 0.25), global_tokens=0,
    )
    assert batch["x"].shape[0] == 4 and np.isfinite(batch["x"]).all()


def test_finalize_beats_preserves_dropped_interior_and_edge_beats_as_br() -> None:
    """Interior monotonic gap beats stay `bR`; backward seams & t<0 extrapolations never stack fake beats."""
    beat_qs = [float(i) for i in range(40)]
    beat_is_db = [(i % 4 == 0) for i in range(40)]
    beat_m_idx = [i // 4 for i in range(40)]
    beat_ts = [(4, 4, 4) for _ in range(40)]

    # Drop anchors for leading 4 beats (beats 0..3 all extrapolate below t=0!),
    # a wide 14-beat interior gap (beats 10..23), and trailing 2 beats.
    anchor_qs = np.asarray(
        [float(i) for i in range(4, 10)] + [float(i) for i in range(24, 38)],
        dtype=np.float64,
    )
    anchor_ts = (anchor_qs - 4.0) * 0.5 + 0.4
    # Inject a backward repeat-seam inversion on beat 30 (drops from beats_sec, marks seam boundary `bR`)
    anchor_ts[anchor_qs == 30.0] = anchor_ts[anchor_qs == 29.0] - 0.1
    measure_cov = {m: 1.0 for m in range(10)}

    beats_sec, dbs_sec, btypes, _tss, qual = _finalize_beats_with_confidence_mask(
        beat_qs,
        beat_is_db,
        beat_m_idx,
        beat_ts,
        anchor_qs,
        anchor_ts,
        measure_cov,
        total_expected_beats=len(beat_qs),
    )

    diffs = np.diff(np.asarray(beats_sec, dtype=np.float64))
    assert np.all(diffs > 0.02)
    assert not np.any(np.isclose(diffs, 0.021, atol=1e-4)), "Fake +0.021 stacked seam beat emitted"
    assert not any(t == 0.0 for t in beats_sec), "Clamped t=0 leading extrapolation emitted"
    assert len(beats_sec) < 40
    assert qual.num_beats == len(beats_sec)
    assert len(dbs_sec) >= 8
    # Interior monotonic gap beats remain present and marked `bR`
    interior_br = [t for t, bt in zip(beats_sec, btypes) if bt == "bR" and 5.0 <= t <= 9.0]
    assert len(interior_br) >= 6
    # `reliable_beat_frac` keeps all 40 expected beats in the denominator
    assert qual.reliable_beat_frac == pytest.approx((len(beats_sec) - qual.num_br_beats) / 40.0)
    assert qual.reliable_beat_frac < 0.65

