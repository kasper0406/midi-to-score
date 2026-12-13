"""Unit, export-audit, 3-lane voice beam, and coupled voice-duration tests for Model 2 v2 (Bet D)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.export_nnx import (
    audit_stablehlo_mlir,
    build_ios_runtime_config,
    check_fp16_parity,
    export_nnx_to_stablehlo,
    run_phase20_smoke_check,
)
from scorer.m2.m2_decode import (
    assign_voices_structured,
    decode_durations_and_voices_coupled,
    decode_durations_structured,
)
from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX, count_parameters
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.train_model2 import (
    _finalize_stitched_voice_log_probs,
    build_model2_window_targets,
    compute_model2_loss,
    load_model2_checkpoint,
    merge_model2_init_params,
    predict_piece_model2,
    save_model2_checkpoint,
)
from scorer.m2.vocab import (
    DURATION_QUARTERS_VOCAB,
    M2_PASS1_DIM,
    M2_PASS2_DIM,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
)
from scorer.musicxml import export_musicxml, validate_musicxml
from scorer.types import NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, ScoreResult


def _make_simple_4_4_grid(num_bars: int = 8, ibi: float = 0.5) -> BeatGridV2:
    n_beats = num_bars * 4
    beats = [ibi * k for k in range(n_beats)]
    dbs = list(range(0, n_beats, 4))
    segs = [MetreSegment(0, len(dbs), PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)]
    return BeatGridV2(beats, dbs, segs, pickup_beats=0, tempo_bpm_median=60.0 / ibi)


def test_full_window_voice_pointer_forward_loss_checkpoint_and_stitching(tmp_path):
    """Full-window `[B, 512, 514]` voice pointer: causality, >32-note targets, loss/grads, ckpt & stitching."""
    cfg = Model2Config(
        d_model=48,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=32,
        full_window_voice_pointer=True,
        pass2_input_dim=M2_PASS2_DIM,
        enable_ottava_head=False,
        use_voice_rel_bias=False,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    model = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(7))

    # 1. Forward pass shape, strict causal lower-triangular mask, and key-padding mask
    rng = np.random.default_rng(123)
    x1 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32)
    x2 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM)).astype(np.float32)
    valid_len = 96
    mask = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask[:, :valid_len] = 1.0

    out = model(jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(mask), deterministic=True)
    v_logits = np.asarray(out["voice_logits"])
    assert v_logits.shape == (1, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)
    assert np.all(np.isfinite(v_logits))
    # Upper triangle (including diagonal j >= i) must be masked to -1e4
    ptr = v_logits[0, :, :M2_WINDOW_NOTES]
    iu, ju = np.triu_indices(M2_WINDOW_NOTES, k=0)
    np.testing.assert_allclose(ptr[iu, ju], -1e4, atol=1e-3)
    # Invalid padded keys j >= valid_len must also be masked to -1e4
    np.testing.assert_allclose(ptr[:, valid_len:], -1e4, atol=1e-3)
    # Valid strictly causal keys 0 <= j < i < valid_len must be unmasked (not -1e4)
    assert np.all(ptr[5, :5] > -1e3)

    # 2. Target builder supervises predecessors > 32 notes apart (e.g. 60 intervening accompaniment notes!)
    grid = _make_simple_4_4_grid(num_bars=12, ibi=0.5)
    notes_long: list[NoteEvent] = []
    refs_long: list[ScoreNoteRef] = []
    # Note 0: bass voice 2 at q=0.0; notes 1..60: fast 16th accompaniment in voice 1; note 61: next bass voice 2!
    notes_long.append(NoteEvent(0.0, 2.0, 40, 85, "bass_0"))
    refs_long.append(ScoreNoteRef("sb0", 40, 0.0, 4.0, 0.0, 4.0, 2, 2, "E", 0, 2))
    for k in range(60):
        q = (k + 1) * 0.25
        t = q * 0.5
        notes_long.append(NoteEvent(t, t + 0.1, 60 + (k % 5), 70, f"acc_{k}"))
        refs_long.append(ScoreNoteRef(f"sa{k}", 60 + (k % 5), q, 0.25, q, 0.25, 2, 1, "C", 0, 4))
    q_b1 = 61 * 0.25
    notes_long.append(NoteEvent(q_b1 * 0.5, q_b1 * 0.5 + 1.0, 43, 85, "bass_1"))
    refs_long.append(ScoreNoteRef("sb1", 43, q_b1, 2.0, q_b1, 2.0, 2, 2, "G", 0, 2))

    b_pos = np.array([n.onset_sec / 0.5 for n in notes_long], dtype=np.float64)
    qpbs = np.ones(len(notes_long), dtype=np.float64)

    tgt_full = build_model2_window_targets(
        notes_long, refs_long, b_pos, qpbs, full_window_voice_pointer=True
    )
    tgt_32 = build_model2_window_targets(
        notes_long, refs_long, b_pos, qpbs, full_window_voice_pointer=False
    )
    assert tgt_full["voice_pos"].shape == (M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)
    assert tgt_32["voice_pos"].shape == (M2_WINDOW_NOTES, 34)
    # 32-lookback target is blind at lag 61 (voice_mask == 0), whereas full-window pointer supervises index 0!
    assert tgt_32["voice_mask"][61] == 0.0
    assert tgt_full["voice_mask"][61] == 1.0
    assert tgt_full["voice_pos"][61, 0] == pytest.approx(1.0)
    assert tgt_full["voice_pos"][0, M2_WINDOW_NOTES] == pytest.approx(1.0)  # new_voice at col 512

    # 3. Loss and gradients flow cleanly into voice_q, voice_k, voice_dist_bias, voice_special_head
    batch = {
        "x1": jnp.asarray(x1),
        "x2": jnp.asarray(x2),
        "valid_mask": jnp.asarray(mask),
        **{k: jnp.asarray(v[None, ...]) for k, v in tgt_full.items()},
    }
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss_fn(p):
        m = nnx.merge(graphdef, p, rest)
        return compute_model2_loss(m, batch, deterministic=True)

    (loss_val, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert np.isfinite(float(loss_val))
    assert np.isfinite(float(aux["voice"]))
    g_p2 = nnx.to_pure_dict(grads)["pass2"]
    assert float(jnp.linalg.norm(g_p2["voice_dist_bias"])) > 0.0
    assert float(jnp.linalg.norm(g_p2["voice_q"]["kernel"])) > 0.0
    assert float(jnp.linalg.norm(g_p2["voice_k"]["kernel"])) > 0.0

    # 4. Checkpoint round-trip preserves full_window_voice_pointer=True
    ckpt_p = tmp_path / "m2_v2.pkl"
    save_model2_checkpoint(ckpt_p, model, cfg, {"step": 10})
    reloaded, extra = load_model2_checkpoint(ckpt_p)
    assert reloaded.config.full_window_voice_pointer is True
    assert extra["step"] == 10
    out_r = reloaded(jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(mask), deterministic=True)
    np.testing.assert_allclose(np.asarray(out_r["voice_logits"]), v_logits, atol=1e-5)

    # 5. Whole-piece multi-window stitching (> 512 notes -> 2 overlapping windows) works end-to-end
    grid_big = _make_simple_4_4_grid(num_bars=45, ibi=0.5)
    big_notes = [
        NoteEvent(0.125 * k, 0.125 * k + 0.10, 48 + (k % 24), 80, f"bn{k}")
        for k in range(600)
    ]
    res_big = predict_piece_model2(reloaded, big_notes, [], grid_big, batch_size=2)
    assert len(res_big.notes) == 600
    assert all(qn.voice in (1, 2, 3) for qn in res_big.notes)


def test_full_window_voice_pointer_stablehlo_audit_and_fp16_parity():
    """Export compact slim Model 2 v2 (`full_window_voice_pointer=True`): 0 forbidden ops, <2M params, FP16 < 0.03."""
    cfg = Model2Config(
        d_model=144,
        num_heads=6,
        pass1_layers=3,
        pass2_layers=4,
        ffn_mult=2,
        voice_dim=48,
        full_window_voice_pointer=True,
        pass2_input_dim=M2_PASS2_DIM,
        enable_ottava_head=False,
        use_voice_rel_bias=False,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    m2 = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))
    assert count_parameters(m2) < 2_000_000

    exp, mlir = export_nnx_to_stablehlo(
        m2.pass2,
        (1, M2_WINDOW_NOTES, M2_PASS2_DIM),
        (1, M2_WINDOW_NOTES),
        dtype=jnp.float32,
        platform="cpu",
    )
    audit = audit_stablehlo_mlir(mlir)
    assert audit["while_ops"] == 0
    assert audit["dynamic_gather_ops"] == 0
    assert audit["scatter_ops"] == 0
    assert audit["custom_call_ops"] == 0

    rng = np.random.default_rng(42)
    x2 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM)).astype(np.float32)
    mask2 = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask2[:, :160] = 1.0

    # Eager vs StableHLO numeric parity (explicit ordered tuple output matching MODEL_IO_CONTRACTS)
    from scorer.m2.export_nnx import resolve_model_io_contract

    direct = m2.pass2(jnp.asarray(x2), jnp.asarray(mask2), deterministic=True)
    p2_contract = resolve_model_io_contract(m2.pass2)
    exported_tuple = exp.call(jnp.asarray(x2), jnp.asarray(mask2))
    assert isinstance(exported_tuple, tuple)
    exported_out = dict(zip(p2_contract.output_names, exported_tuple))
    assert exported_out["voice_logits"].shape == (1, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)
    for k in direct:
        np.testing.assert_allclose(np.asarray(exported_out[k]), np.asarray(direct[k]), rtol=1e-4, atol=1e-5)

    # FP16 parity < 0.03 across all heads
    parity = check_fp16_parity(m2.pass2, x2, mask2)
    assert max(parity.values()) < 0.03, f"FP16 parity exceeded 0.03: {parity}"

    # Runtime config metadata reflects full_window_voice_pointer=True and 514 logits
    m1 = SymbolicBeatTrackerNNX(Model1Config(d_model=32, num_heads=2, num_layers=1), rngs=nnx.Rngs(0))
    rcfg = build_ios_runtime_config(m1, {}, m2)
    assert rcfg["models"]["model2_pass2"]["full_window_voice_pointer"] is True
    assert rcfg["models"]["model2_pass2"]["voice_logits_dim"] == 514

    # Smoke check helper also passes cleanly with full_window_voice_pointer=True
    smoke = run_phase20_smoke_check(save_mlir_dir=None, full_window_voice_pointer=True)
    assert smoke["model2_pass2_audit"]["while_ops"] == 0
    assert smoke["model2_pass2_audit"]["dynamic_gather_ops"] == 0
    assert smoke["model2_pass2_audit"]["scatter_ops"] == 0
    assert smoke["model2_pass2_audit"]["custom_call_ops"] == 0
    assert max(smoke["model2_pass2_fp16_max_abs_err"].values()) < 0.03


def test_three_lane_voice_beam_fugue_homophony_and_long_range_pointer(tmp_path):
    """3-lane beam separates a 3-voice fugue cleanly, never fragments arpeggios, and uses 514-class pointers."""
    grid = _make_simple_4_4_grid(num_bars=4, ibi=0.5)

    # 1. 3-voice fugue on Staff 1:
    #    - Soprano (v1): whole notes C5(72), D5(74) at q=0, 4 (dur=4.0)
    #    - Alto    (v2): half notes G4(67), A4(69), F4(65), G4(67) at q=0, 2, 4, 6 (dur=2.0)
    #    - Tenor   (v3): moving quarters E4(64), D4(62), C4(60), D4(62), ... at q=0..7 (dur=1.0)
    fugue_spec = [
        (0.0, 4.0, 72, 1), (0.0, 2.0, 67, 2), (0.0, 1.0, 64, 3),
        (1.0, 1.0, 62, 3),
        (2.0, 2.0, 69, 2), (2.0, 1.0, 60, 3),
        (3.0, 1.0, 62, 3),
        (4.0, 4.0, 74, 1), (4.0, 2.0, 65, 2), (4.0, 1.0, 64, 3),
        (5.0, 1.0, 62, 3),
        (6.0, 2.0, 67, 2), (6.0, 1.0, 60, 3),
        (7.0, 1.0, 62, 3),
    ]
    qnotes: list[QuantizedNote] = []
    for idx, (on_q, dur_q, pitch, _gt_v) in enumerate(fugue_spec):
        meas, bib, _ = grid.beat_to_bar_and_beat(on_q)
        qnotes.append(
            QuantizedNote(
                f"f{idx}", pitch, on_q * 0.5, (on_q + dur_q) * 0.5, 80,
                on_q, dur_q, on_q, dur_q, int(meas), float(bib), 4, 1, 1,
                step="C", alter=0, octave=4,
            )
        )

    # Provide clean 514-class full-window voice_logits favoring each voice's true predecessor
    n = len(qnotes)
    v_logits = np.full((n, M2_WINDOW_NOTES + 2), -6.0, dtype=np.float32)
    last_by_v: dict[int, int] = {}
    for idx, (_on_q, _dur_q, _pitch, gt_v) in enumerate(fugue_spec):
        if gt_v in last_by_v:
            v_logits[idx, last_by_v[gt_v]] = 4.0
        else:
            v_logits[idx, M2_WINDOW_NOTES] = 3.0  # new_voice
        last_by_v[gt_v] = idx

    assign_voices_structured(qnotes, voice_logits=v_logits, full_window_pointer=True, max_voices_per_staff=3)
    assigned_by_gt = {v: {qnotes[i].voice for i, sp in enumerate(fugue_spec) if sp[3] == v} for v in (1, 2, 3)}
    # All 3 voices must be cleanly separated into 3 distinct lanes `{1, 2, 3}` with zero mixing
    assert all(len(s) == 1 for s in assigned_by_gt.values()), f"Voices mixed: {assigned_by_gt}"
    assert set().union(*assigned_by_gt.values()) == {1, 2, 3}

    # Verify MusicXML 3.1 DTD validity with 3 voices on one staff
    res = ScoreResult(grid.to_legacy_beat_grid(), 0, "major", qnotes, [], title="3-Voice Fugue")
    xml_path = tmp_path / "fugue3.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True and val["partitura_notes"] == n

    # 2. Homophonic arpeggio must NOT fragment into Voice 3 (stays cleanly in Voice 1)
    arp_pitches = [48, 55, 60, 64, 67, 64, 60, 55] * 2
    arp_qnotes = []
    for idx, p in enumerate(arp_pitches):
        on_q = 0.5 * idx
        meas, bib, _ = grid.beat_to_bar_and_beat(on_q)
        arp_qnotes.append(
            QuantizedNote(
                f"a{idx}", p, on_q * 0.5, on_q * 0.5 + 0.22, 76,
                on_q, 0.5, on_q, 0.5, int(meas), float(bib), 4, 2, 1,
            )
        )
    arp_logits = np.full((len(arp_qnotes), 34), -4.0, dtype=np.float32)
    arp_logits[0, 32] = 3.0
    for idx in range(1, len(arp_qnotes)):
        arp_logits[idx, 0] = 4.0  # lag 1 predecessor
    assign_voices_structured(arp_qnotes, voice_logits=arp_logits, full_window_pointer=False, max_voices_per_staff=3)
    assert all(qn.voice == 1 for qn in arp_qnotes), f"Arpeggio fragmented: {[qn.voice for qn in arp_qnotes]}"


def test_coupled_voice_duration_preserves_held_bass_under_moving_eighths(tmp_path):
    """Coupled decoder preserves a pedaled Voice-2 half-note bass while Voice-1 plays moving 8ths on the same staff."""
    grid = _make_simple_4_4_grid(num_bars=2, ibi=0.5)  # 1 quarter = 0.5 sec

    # LH (staff_id=1 / staff=2):
    # - Beat 0.0: Bass C2 (pitch=36), finger released early at 0.22s under sustain pedal [0.0, 2.0s], true dur = 2.0q
    # - Beats 0.5, 1.0, 1.5: Voice-1 accompaniment 8ths G3(55), C4(60), E4(64) (dur = 0.5q)
    # - Beat 2.0: Next Bass G2 (pitch=43), finger released early at 1.22s under sustain pedal [1.0, 2.0s], true dur = 2.0q
    # - Beats 2.5, 3.0, 3.5: Voice-1 accompaniment 8ths D4(62), G3(55), B3(59) (dur = 0.5q)
    spec = [
        # (onset_q, finger_dur_sec, pitch, gt_voice, gt_dur_q)
        (0.0, 0.22, 36, 2, 2.0),
        (0.5, 0.20, 55, 1, 0.5),
        (1.0, 0.20, 60, 1, 0.5),
        (1.5, 0.20, 64, 1, 0.5),
        (2.0, 0.22, 43, 2, 2.0),
        (2.5, 0.20, 62, 1, 0.5),
        (3.0, 0.20, 55, 1, 0.5),
        (3.5, 0.20, 59, 1, 0.5),
        (4.0, 0.50, 36, 2, 2.0),
    ]
    notes = [
        NoteEvent(on_q * 0.5, on_q * 0.5 + fdur, pitch, 82, f"n{i}")
        for i, (on_q, fdur, pitch, _v, _d) in enumerate(spec)
    ]
    pedals = [PedalInterval(0.0, 0.98, 1.0), PedalInterval(1.0, 1.98, 1.0)]
    n = len(notes)
    onset_beats = np.array([s[0] for s in spec], dtype=np.float64)
    staff_ids = np.ones(n, dtype=np.int32)  # all LH (staff 2)
    is_grace = np.zeros(n, dtype=bool)

    idx_eighth = int(DURATION_QUARTERS_VOCAB.index(0.5))
    idx_half = int(DURATION_QUARTERS_VOCAB.index(2.0))

    # Ambiguous neural duration logits on the pedaled bass notes (0.5q slightly higher than 2.0q in raw logits,
    # mimicking a model confused by early finger release under sustain pedal, with 2.0q cleanly in top-2!)
    dur_logits = np.full((n, NUM_DURATION_CLASSES), -5.0, dtype=np.float32)
    dur_log_q = np.zeros(n, dtype=np.float32)
    for i, (_on_q, _fdur, _pitch, gt_v, _gt_d) in enumerate(spec):
        if gt_v == 2:
            dur_logits[i, idx_eighth] = 1.6
            dur_logits[i, idx_half] = 1.35
            dur_log_q[i] = math.log2(1.0)
        else:
            dur_logits[i, idx_eighth] = 3.0
            dur_log_q[i] = math.log2(0.5)

    # Voice logits link bass notes (0 -> 4 -> 8) and accompaniment notes (1 -> 2 -> 3 -> 5 -> 6 -> 7)
    v_logits = np.full((n, 34), -5.0, dtype=np.float32)
    last_v: dict[int, int] = {}
    for i, (_on_q, _fdur, _pitch, gt_v, _gt_d) in enumerate(spec):
        if gt_v in last_v:
            lag = i - last_v[gt_v]
            v_logits[i, lag - 1] = 4.0
        else:
            v_logits[i, 32] = 3.0
        last_v[gt_v] = i

    # 1. Old uncoupled decoder truncates bass notes 0 & 4 to 0.5q (next_staff_q = 0.5q!)
    uncoupled_durs, _, _ = decode_durations_structured(
        notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace,
        pedals=pedals, offset_semantics=0.0,
    )
    assert uncoupled_durs[0] == pytest.approx(0.5)
    assert uncoupled_durs[4] == pytest.approx(0.5)

    # 2. Coupled decoder separates bass vs 8ths into distinct voices, sees next_lane_q=2.0q, and restores 2.0q!
    qnotes = []
    for i, nt in enumerate(notes):
        meas, bib, _ = grid.beat_to_bar_and_beat(float(onset_beats[i]))
        qnotes.append(
            QuantizedNote(
                nt.note_id, nt.pitch, nt.onset_sec, nt.offset_sec, nt.velocity,
                float(onset_beats[i]), 1.0, float(onset_beats[i]), 1.0,
                int(meas), float(bib), 4, 2, 1, under_pedal=(i in (0, 4)),
                step="C", alter=0, octave=4,
            )
        )
    coupled_durs, _, _ = decode_durations_and_voices_coupled(
        notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace,
        qnotes, voice_logits=v_logits, full_window_pointer=False,
        pedals=pedals, offset_semantics=0.0,
    )
    assert coupled_durs[0] == pytest.approx(2.0), f"Bass note 0 truncated: {coupled_durs[0]}"
    assert coupled_durs[4] == pytest.approx(2.0), f"Bass note 4 truncated: {coupled_durs[4]}"
    assert qnotes[0].voice == qnotes[4].voice == qnotes[8].voice
    assert qnotes[0].voice != qnotes[1].voice
    for k in (1, 2, 3, 5, 6, 7):
        assert coupled_durs[k] == pytest.approx(0.5)

    # 3. Exported MusicXML passes MusicXML 3.1 DTD validation AND preserves actual note content
    res = ScoreResult(grid.to_legacy_beat_grid(), 0, "major", qnotes, [], title="Coupled Bass Pedal")
    xml_path = tmp_path / "coupled_bass.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True and val["partitura_notes"] == n

    import xml.etree.ElementTree as ET

    root = ET.parse(xml_path).getroot()
    divs = int(root.findtext(".//measure[@number='1']/attributes/divisions") or "1")
    # Measure 1 must contain the un-truncated half-note bass C2 (2.0q = 2*divs) in a distinct voice from 8ths
    m1_notes = root.findall(".//measure[@number='1']/note")
    c2_els = [
        el for el in m1_notes
        if el.find("pitch") is not None
        and el.findtext("pitch/step") == "C"
        and el.findtext("pitch/octave") == "2"
    ]
    assert len(c2_els) == 1
    assert int(c2_els[0].findtext("duration")) == 2 * divs
    g3_els = [
        el for el in m1_notes
        if el.find("pitch") is not None
        and el.findtext("pitch/step") == "G"
        and el.findtext("pitch/octave") == "3"
    ]
    assert len(g3_els) >= 1 and g3_els[0].findtext("voice") != c2_els[0].findtext("voice")


def test_stitched_voice_anchor_eliminates_window_boundary_bias():
    """Multi-window stitching anchors logits to `new_voice` so uniform logits yield exact 1/90 at seam row 88."""
    n_total = 600
    w = M2_WINDOW_NOTES  # 512
    v_lb_dim = w - 1  # 511
    starts = [0, 88]
    tri_w = np.minimum(np.arange(1, w + 1, dtype=np.float32), np.arange(w, 0, -1, dtype=np.float32))
    tri_w = np.maximum(0.1, tri_w / (w * 0.5))

    acc_v_lb = np.zeros((n_total, v_lb_dim), dtype=np.float64)
    w_v_lb = np.zeros((n_total, v_lb_dim), dtype=np.float64)
    acc_v_spec = np.zeros((n_total, 2), dtype=np.float64)
    w_node = np.zeros((n_total,), dtype=np.float64)

    li_512, lj_512 = np.tril_indices(w, k=-1)
    d_512 = li_512 - lj_512 - 1

    # Identical 0.0 relative logits on every legal predecessor, new_voice, and chord_mate
    for s in starts:
        cnt = min(w, n_total - s)
        ww = tri_w[:cnt].copy()
        if s == 0:
            ww = np.maximum(ww, 0.5)
        if s + cnt >= n_total:
            ww = np.maximum(ww, 0.5)
        w_node[s : s + cnt] += ww
        # vo_rel is 0.0 everywhere on legal classes -> acc stays 0.0 while weights accumulate
        w_edge = np.minimum(ww[li_512], ww[lj_512])
        w_v_lb[s + li_512, d_512] += w_edge

    stitched_lb, stitched_spec = _finalize_stitched_voice_log_probs(acc_v_lb, w_v_lb, acc_v_spec, w_node)
    # At seam row 88 (88 legal predecessors + 2 specials = 90 legal classes): every legal prob must be EXACT 1/90!
    p_nv_88 = math.exp(float(stitched_spec[88, 0]))
    p_cm_88 = math.exp(float(stitched_spec[88, 1]))
    p_pred87 = math.exp(float(stitched_lb[88, 0]))
    assert p_nv_88 == pytest.approx(1.0 / 90.0, rel=1e-5)
    assert p_cm_88 == pytest.approx(1.0 / 90.0, rel=1e-5)
    assert p_pred87 == pytest.approx(1.0 / 90.0, rel=1e-5)


def test_warm_start_v030_to_v2_param_merge_strict_allowlist():
    """Warm-starting v0.3.0 -> v2 migrates voice_dist_bias cleanly and rejects unexpected/Pass-1 missing keys."""
    cfg_v1 = Model2Config(d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=32, full_window_voice_pointer=False)
    cfg_v2 = Model2Config(d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=32, full_window_voice_pointer=True)
    cfg_v2_wide = Model2Config(d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=48, full_window_voice_pointer=True)

    m_v1 = TwoPassNoteRefinerNNX(cfg_v1, rngs=nnx.Rngs(1))
    m_v2 = TwoPassNoteRefinerNNX(cfg_v2, rngs=nnx.Rngs(2))
    m_v2_w = TwoPassNoteRefinerNNX(cfg_v2_wide, rngs=nnx.Rngs(3))

    p_v1 = nnx.to_pure_dict(nnx.split(m_v1, nnx.Param, ...)[1])
    p_v2 = nnx.to_pure_dict(nnx.split(m_v2, nnx.Param, ...)[1])
    p_v2_w = nnx.to_pure_dict(nnx.split(m_v2_w, nnx.Param, ...)[1])

    # 1. Same voice_dim migration: only voice_dist_bias is newly initialized, voice_q/k & pass1 copied verbatim
    merged, skipped = merge_model2_init_params(p_v2, p_v1, allow_voice_pointer_migration=True, allow_voice_head_resize=False)
    assert skipped == ["pass2.voice_dist_bias"]
    np.testing.assert_allclose(np.asarray(merged["pass1"]["in_proj"]["kernel"]), np.asarray(p_v1["pass1"]["in_proj"]["kernel"]))
    np.testing.assert_allclose(np.asarray(merged["pass2"]["voice_q"]["kernel"]), np.asarray(p_v1["pass2"]["voice_q"]["kernel"]))

    # 2. Explicit voice_dim resize: voice_q/k resized & freshly initialized
    merged_w, skipped_w = merge_model2_init_params(p_v2_w, p_v1, allow_voice_pointer_migration=True, allow_voice_head_resize=True)
    assert any("voice_dist_bias" in k for k in skipped_w)
    assert any("voice_q.kernel" in k for k in skipped_w)
    assert merged_w["pass2"]["voice_q"]["kernel"].shape == (48, 48)

    # 3. Missing Pass-1 key MUST fail loudly even during voice migration!
    p_v1_broken = {**p_v1, "pass1": {k: v for k, v in p_v1["pass1"].items() if k != "onset_head"}}
    with pytest.raises(ValueError, match="pass1.onset_head"):
        merge_model2_init_params(p_v2, p_v1_broken, allow_voice_pointer_migration=True, allow_voice_head_resize=True)


def test_full_length_nonzero_bias_fp16_and_bf16_parity_and_multipositives():
    """Full 512-note lag-511 nonzero distance bias parity (FP16 & BF16) + multi-positive chord targets."""
    cfg = Model2Config(
        d_model=144, num_heads=6, pass1_layers=1, pass2_layers=2, ffn_mult=2,
        voice_dim=48, full_window_voice_pointer=True, pass2_input_dim=M2_PASS2_DIM,
        enable_ottava_head=False, use_voice_rel_bias=False, dropout_rate=0.0, compute_dtype="float32",
    )
    m2 = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))
    m2.pass2.voice_dist_bias[...] = jnp.linspace(-0.4, 0.4, m2.pass2.voice_dist_bias[...].shape[0], dtype=jnp.float32)

    rng = np.random.default_rng(99)
    x2 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM)).astype(np.float32)
    mask_full = np.ones((1, M2_WINDOW_NOTES), dtype=np.float32)  # exercises lag 511!

    parity = check_fp16_parity(m2.pass2, x2, mask_full)
    assert max(parity.values()) < 0.03, f"Full-length nonzero-bias FP16 parity failed: {parity}"

    # Verify BF16 forward stays finite and within expected 7-bit mantissa tolerance on legal logits
    gd, st = nnx.split(m2.pass2)
    st_bf16 = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if isinstance(a, jax.Array) and jnp.issubdtype(a.dtype, jnp.floating) else a, st)
    out_fp32 = np.asarray(m2.pass2(jnp.asarray(x2), jnp.asarray(mask_full), deterministic=True)["voice_logits"][0], dtype=np.float32)
    out_bf16 = np.asarray(nnx.merge(gd, st_bf16)(jnp.asarray(x2, dtype=jnp.bfloat16), jnp.asarray(mask_full, dtype=jnp.bfloat16), deterministic=True)["voice_logits"][0], dtype=np.float32)
    assert np.all(np.isfinite(out_bf16))
    legal = out_fp32 > -9000.0
    assert float(np.max(np.abs(out_fp32[legal] - out_bf16[legal]))) < 0.12

    # Multi-positive chord target normalization: second note of chord at q=1.0 links to prev (idx 0),
    # chord mate (idx 1), AND special class chord_mate (col 513), each receiving exact weight 1/3!
    notes = [
        NoteEvent(0.0, 0.4, 60, 80, "n0"),
        NoteEvent(0.5, 0.9, 64, 80, "n1"),
        NoteEvent(0.5, 0.9, 67, 80, "n2"),
    ]
    refs = [
        ScoreNoteRef("s0", 60, 0.0, 1.0, 0.0, 1.0, 1, 1, "C", 0, 4),
        ScoreNoteRef("s1", 64, 1.0, 1.0, 1.0, 1.0, 1, 1, "E", 0, 4),
        ScoreNoteRef("s2", 67, 1.0, 1.0, 1.0, 1.0, 1, 1, "G", 0, 4),
    ]
    tgt = build_model2_window_targets(
        notes, refs, np.array([0.0, 1.0, 1.0]), np.ones(3), full_window_voice_pointer=True
    )
    assert tgt["voice_mask"][2] == 1.0
    assert tgt["voice_pos"][2, 0] == pytest.approx(1.0 / 3.0)
    assert tgt["voice_pos"][2, 1] == pytest.approx(1.0 / 3.0)
    assert tgt["voice_pos"][2, M2_WINDOW_NOTES + 1] == pytest.approx(1.0 / 3.0)
    assert float(np.sum(tgt["voice_pos"][2])) == pytest.approx(1.0)


def test_decoder_edge_cases_second_pass_grace_pickup_three_voice_entrance_and_pedals(tmp_path):
    """Verify edge cases: empty/1-note, max_voices=1, 2nd-pass consistency, grace, pickup, 1-held+2-enter, nested pedals."""
    from scorer.m2.m2_decode import compute_duration_candidates, refine_durations_by_voice_lane

    grid = _make_simple_4_4_grid(num_bars=4, ibi=0.5)

    # 1. Empty & single-note safety + max_voices_per_staff=1 enforcement
    d_empty, g_empty, c_empty = decode_durations_and_voices_coupled(
        [], grid, np.empty(0), np.empty(0, dtype=np.int32),
        np.empty((0, NUM_DURATION_CLASSES)), np.empty(0), np.empty(0, dtype=bool), [],
    )
    assert d_empty.size == 0 and g_empty.size == 0 and c_empty.size == 0

    one_n = [NoteEvent(0.0, 0.4, 60, 80, "only")]
    one_qn = [QuantizedNote("only", 60, 0.0, 0.4, 80, 0.0, 1.0, 0.0, 1.0, 1, 0.0, 4, 1, 1)]
    d1, _, _ = decode_durations_and_voices_coupled(
        one_n, grid, np.array([0.0]), np.array([0], dtype=np.int32),
        np.zeros((1, NUM_DURATION_CLASSES), dtype=np.float32), np.zeros(1, dtype=np.float32),
        np.array([False]), one_qn, max_voices_per_staff=1,
    )
    assert d1.size == 1 and one_qn[0].voice == 1
    with pytest.raises(ValueError):
        assign_voices_structured(one_qn, max_voices_per_staff=0)

    # 2. Second-voice-pass consistency: returned durations ALWAYS match refine_durations_by_voice_lane on final voices
    rng = np.random.default_rng(42)
    n6 = 6
    t6 = np.arange(n6) * 0.5
    st6 = np.zeros(n6, dtype=np.int32)
    gr6 = np.zeros(n6, dtype=bool)
    for _ in range(30):
        p6 = rng.integers(55, 74, n6)
        nts6 = [NoteEvent(float(q * 0.5), float(q * 0.5 + 0.35), int(pi), 80, str(i)) for i, (q, pi) in enumerate(zip(t6, p6))]
        qns6 = [QuantizedNote(str(i), nt.pitch, nt.onset_sec, nt.offset_sec, 80, float(q), 1.0, float(q), 1.0, 1, float(q), 4, 1, 1) for i, (q, nt) in enumerate(zip(t6, nts6))]
        logits6 = np.full((n6, NUM_DURATION_CLASSES), -12.0, dtype=np.float32)
        logits6[:, [DURATION_QUARTERS_VOCAB.index(x) for x in (0.5, 1.0, 2.0)]] = rng.normal(size=(n6, 3))
        dl6 = rng.uniform(-0.7, 0.7, n6).astype(np.float32)
        vo6 = rng.normal(size=(n6, 34)).astype(np.float32)
        for i in range(n6):
            vo6[i, i:32] = -10000.0
        d_ret, _, _ = decode_durations_and_voices_coupled(nts6, grid, t6, st6, logits6, dl6, gr6, qns6, voice_logits=vo6)
        v_fin = np.array([q.voice for q in qns6], dtype=np.int64)
        c6 = compute_duration_candidates(nts6, grid, t6, logits6, dl6, gr6)
        d_chk, _, _ = refine_durations_by_voice_lane(c6, st6, v_fin)
        np.testing.assert_allclose(d_ret, d_chk, atol=1e-9)

    # 3. Grace note between two principal attacks must NOT shorten preceding principal note's duration
    idx_q = int(DURATION_QUARTERS_VOCAB.index(1.0))
    idx_e = int(DURATION_QUARTERS_VOCAB.index(0.5))
    g_notes = [
        NoteEvent(0.0, 0.45, 60, 80, "p0"),
        NoteEvent(0.45, 0.49, 62, 70, "gr1"),
        NoteEvent(0.5, 0.95, 64, 80, "p2"),
    ]
    g_ob = np.array([0.0, 0.9, 1.0])
    g_st = np.zeros(3, dtype=np.int32)
    g_isg = np.array([False, True, False])
    g_dl = np.full((3, NUM_DURATION_CLASSES), -5.0, dtype=np.float32)
    g_dl[0, idx_e] = 1.4
    g_dl[0, idx_q] = 1.2  # 1.0q is in top-2 and matches principal gap 1.0q!
    g_dl[2, idx_q] = 3.0
    g_dlog = np.array([math.log2(0.75), -3.0, 0.0], dtype=np.float32)
    c_gr = compute_duration_candidates(g_notes, grid, g_ob, g_dl, g_dlog, g_isg)
    d_gr, _, _ = refine_durations_by_voice_lane(c_gr, g_st, np.ones(3, dtype=np.int64))
    assert d_gr[0] == pytest.approx(1.0)

    # 4. Pickup measure (1-beat 4/4 pickup): bar_rem_q at beat 0 must be 1.0q, NOT 4.0q!
    pu_grid = BeatGridV2(
        beats_sec=[0.5 * k for k in range(13)],
        downbeat_indices=[1, 5, 9],
        metre_segments=[MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=1,
        tempo_bpm_median=120.0,
    )
    pu_notes = [NoteEvent(0.0, 0.45, 67, 80, "pu0"), NoteEvent(0.5, 0.95, 72, 85, "db1")]
    pu_c = compute_duration_candidates(
        pu_notes, pu_grid, np.array([0.0, 1.0]),
        np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32), np.zeros(2, dtype=np.float32),
        np.array([False, False]),
    )
    assert pu_c["bar_rem_q"][0] == pytest.approx(1.0)

    # 5. Lane 3 opens cleanly when 1 voice is held and 2 distinct-duration voices enter together
    ent_qnotes = [
        QuantizedNote("e0", 72, 0.0, 2.0, 80, 0.0, 4.0, 0.0, 4.0, 1, 0.0, 4, 1, 1),  # Soprano held 4q
        QuantizedNote("e1", 67, 0.5, 1.5, 80, 1.0, 2.0, 1.0, 2.0, 1, 1.0, 4, 1, 1),  # Alto enters 2q
        QuantizedNote("e2", 60, 0.5, 1.0, 80, 1.0, 1.0, 1.0, 1.0, 1, 1.0, 4, 1, 1),  # Tenor enters 1q
        QuantizedNote("e3", 62, 1.0, 1.5, 80, 2.0, 1.0, 2.0, 1.0, 1, 2.0, 4, 1, 1),  # Tenor continues 1q
    ]
    ent_v = np.full((4, 34), -6.0, dtype=np.float32)
    ent_v[0, 32] = 4.0
    ent_v[1, 32] = 4.0
    ent_v[2, 32] = 4.0
    ent_v[3, 0] = 5.0  # links e3 -> e2
    assign_voices_structured(ent_qnotes, voice_logits=ent_v, full_window_pointer=False, max_voices_per_staff=3)
    assert len({ent_qnotes[0].voice, ent_qnotes[1].voice, ent_qnotes[2].voice}) == 3
    assert ent_qnotes[3].voice == ent_qnotes[2].voice

    # 6. Nested overlapping pedals work identically under finger-release (0.0) and acoustic (1.0) semantics
    nested_peds = [PedalInterval(0.0, 3.0, 1.0), PedalInterval(0.2, 0.6, 1.0)]
    np_notes = [NoteEvent(0.0, 0.25, 48, 80, "b0"), NoteEvent(2.5, 2.9, 55, 80, "b1")]
    c_fr = compute_duration_candidates(
        np_notes, grid, np.array([0.0, 5.0]),
        np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32), np.zeros(2, dtype=np.float32),
        np.array([False, False]), pedals=nested_peds, offset_semantics=0.0,
    )
    c_ac = compute_duration_candidates(
        np_notes, grid, np.array([0.0, 5.0]),
        np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32), np.zeros(2, dtype=np.float32),
        np.array([False, False]), pedals=nested_peds, offset_semantics=1.0,
    )
    # Under nested pedal [0.0, 3.0] containing [0.2, 0.6], finger-release extends eff_sound_dur_sec to 3.0s (not 0.6s!)
    assert bool(c_fr["under_pedal"][0]) is True
    assert float(c_fr["eff_sound_dur_sec"][0]) == pytest.approx(2.5, abs=0.6)
    assert float(c_ac["eff_sound_dur_sec"][0]) == pytest.approx(0.25)

    # 7. Parsed MusicXML cross-barline tie + chord check
    tie_qnotes = [
        QuantizedNote("t0", 60, 1.5, 2.5, 80, 3.0, 2.0, 3.0, 2.0, 1, 3.0, 4, 1, 1, step="C", alter=0, octave=4),
        QuantizedNote("t1", 64, 1.5, 2.5, 80, 3.0, 2.0, 3.0, 2.0, 1, 3.0, 4, 1, 1, step="E", alter=0, octave=4),
    ]
    res_tie = ScoreResult(grid.to_legacy_beat_grid(), 0, "major", tie_qnotes, [], title="Tie Chord")
    xml_tie = tmp_path / "tie_chord.musicxml"
    export_musicxml(res_tie, xml_tie)
    val_tie = validate_musicxml(xml_tie)
    assert val_tie["valid"] is True and val_tie["tie_starts"] == 2 and val_tie["tie_stops"] == 2
    root_t = ET.parse(xml_tie).getroot()
    assert len(root_t.findall(".//measure[@number='1']/note/chord")) == 1
    assert len(root_t.findall(".//measure[@number='2']/note/chord")) == 1


def test_ios_memo_determinism_stable_sort_seq_mean_and_chunked_stitching() -> None:
    """Verify Item #10 stable sorting >16 equal-pitch clusters, deterministic sequential float64 means, and chunked stitching parity."""
    from scorer.m2.features import encode_note_window_features
    from scorer.m2.m2_decode import _seq_mean_f64, assign_voices_structured, compute_duration_candidates

    # 1. >16 simultaneous notes with equal pitches preserve exact deterministic input order (stable sort)
    grid = _make_simple_4_4_grid(num_bars=2, ibi=0.5)
    cluster_notes = [
        NoteEvent(0.0, 0.25, 60 if k < 20 else 64, 70 + (k % 30), f"c{k}")
        for k in range(24)
    ]
    b_pos = np.zeros(24, dtype=np.float64)
    bib = np.zeros(24, dtype=np.float64)
    ibis = np.full(24, 0.5, dtype=np.float64)
    g_ids = np.full(24, 2, dtype=np.int32)
    qpbs = np.ones(24, dtype=np.float64)
    confs = np.ones(24, dtype=np.float64)
    feats_c, _ = encode_note_window_features(cluster_notes, [], b_pos, bib, ibis, g_ids, qpbs, confs)
    # Ranks among the 20 identical pitch=60 notes must strictly increase 0/23 .. 19/23!
    expected_ranks = np.arange(20, dtype=np.float32) / 23.0
    np.testing.assert_allclose(feats_c[:20, 21], expected_ranks, atol=1e-6)
    assert not np.any(np.signbit(feats_c[feats_c == 0.0]))

    # 2. 24-class duration top-k tie breaking stays deterministic in true descending order ([0, 1, 2])
    tied_logits = np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32)
    tied_dlog = np.zeros(2, dtype=np.float32)
    cands = compute_duration_candidates(
        cluster_notes[:2], grid, np.array([0.0, 1.0]), tied_logits, tied_dlog,
        np.array([False, False]), reg_weight=0.0, top_k=3,
    )
    assert cands["top_k_classes"].shape == (2, 3)
    assert cands["top_k_classes"][0].tolist() == [0, 1, 2]
    assert cands["top_k_classes"][1].tolist() == [0, 1, 2]

    # 3. Sequential float64 mean matches explicit accumulation and handles symmetric 4-note chord deterministically
    vals = [1.0 / 3.0, 2.0 / 3.0, 1.0 / 6.0, 0.25]
    acc = 0.0
    for v in vals:
        acc += v
    assert _seq_mean_f64(vals) == acc / 4.0

    sym_q = [
        QuantizedNote(f"s{k}", p, 0.0, 0.5, 80, 0.0, 1.0, 0.0, 1.0, 1, 0.0, 4, 1, 1)
        for k, p in enumerate((72, 68, 64, 60))
    ]
    v_lg = np.full((4, 34), -4.0, dtype=np.float32)
    v_lg[:, 32] = 0.0   # new_voice
    v_lg[:, 33] = 3.0   # chord_mate
    assign_voices_structured(sym_q, voice_logits=v_lg, full_window_pointer=False)
    assert [q.voice for q in sym_q] == [1, 1, 1, 1]

    # 4. Chunked _finalize_stitched_voice_log_probs is bit-identical across chunk sizes
    rng = np.random.default_rng(77)
    n_test = 60
    acc_v_lb = rng.normal(0.0, 2.0, size=(n_test, 511))
    w_v_lb = rng.uniform(0.0, 2.0, size=(n_test, 511))
    w_v_lb[0, :] = 0.0
    acc_v_spec = rng.normal(0.0, 2.0, size=(n_test, 2))
    w_node = rng.uniform(0.5, 2.0, size=(n_test,))
    lb_1, sp_1 = _finalize_stitched_voice_log_probs(acc_v_lb, w_v_lb, acc_v_spec, w_node, chunk_rows=1024)
    lb_c, sp_c = _finalize_stitched_voice_log_probs(acc_v_lb, w_v_lb, acc_v_spec, w_node, chunk_rows=7)
    np.testing.assert_array_equal(lb_1, lb_c)
    np.testing.assert_array_equal(sp_1, sp_c)


def test_compute_repeat_writing_inconsistency() -> None:
    """Verify non-overlapping repeat-writing inconsistency metric across octave, voice, and bar position."""
    from scorer.m2.diagnostics import compute_repeat_writing_inconsistency
    from scorer.types import BeatGrid, ScoreResult, TimeSignature

    g4 = BeatGrid([0.5 * i for i in range(17)], [0.0, 2.0, 4.0, 6.0], [0, 4, 8, 12], TimeSignature(4, 4), 0, 120.0)

    def _fig(prefix: str, q_start: float, ps=(60, 64, 67, 72), voice: int = 1):
        out = []
        for idx, p in enumerate(ps):
            q = q_start + 0.5 * idx
            m = int(q // 4.0) + 1
            bib = q - (m - 1) * 4.0
            out.append(
                QuantizedNote(
                    f"{prefix}_{idx}", p, q * 0.5, q * 0.5 + 0.25, 80,
                    q, 0.5, q, 0.5, m, bib, 4, 1, voice,
                    "C", 0, (p // 12) - 1,
                )
            )
        return out

    # 1. Consistent repeated 4-attack figure + consecutive repeating ostinato (non-overlapping check prevents self-match noise)
    consistent_notes = _fig("a", 0.0) + _fig("b", 4.0)
    inc_ok = compute_repeat_writing_inconsistency(ScoreResult(g4, 0, "major", consistent_notes, []))
    assert inc_ok["total_repeated_figures"] == 1
    assert inc_ok["any_inconsistent"] == 0

    g24 = BeatGrid([0.5 * i for i in range(17)], [0.0, 1.0, 2.0, 3.0, 4.0], [0, 2, 4, 6, 8], TimeSignature(2, 4), 0, 120.0)
    ostinato_notes = (
        _fig("o0", 0.0, ps=(60, 64, 60, 64))
        + _fig("o1", 2.0, ps=(60, 64, 60, 64))
        + _fig("o2", 4.0, ps=(60, 64, 60, 64))
    )
    inc_ost = compute_repeat_writing_inconsistency(ScoreResult(g24, 0, "major", ostinato_notes, []))
    assert inc_ost["total_repeated_figures"] >= 2
    assert inc_ost["bar_pos_inconsistent"] == 0
    assert inc_ost["any_inconsistent"] == 0

    # 2. Voice divergence
    voice_diff_notes = _fig("a", 0.0, voice=1) + _fig("b", 4.0, voice=2)
    inc_v = compute_repeat_writing_inconsistency(ScoreResult(g4, 0, "major", voice_diff_notes, []))
    assert inc_v["voice_inconsistent"] == 1
    assert inc_v["octave_inconsistent"] == 0
    assert inc_v["bar_pos_inconsistent"] == 0

    # 3. Bar-position shift divergence
    pos_diff_notes = _fig("a", 0.0) + _fig("b", 4.5)
    inc_p = compute_repeat_writing_inconsistency(ScoreResult(g4, 0, "major", pos_diff_notes, []))
    assert inc_p["bar_pos_inconsistent"] == 1
    assert inc_p["any_inconsistent"] == 1

    # 4. Octave shift on second statement: sustained low C4 on staff 1 blocks 8va in m1, then 8va triggers in m2-m3
    high_ps = (90, 92, 94, 96)
    oct_notes = (
        [QuantizedNote("low_lock", 60, 0.0, 2.0, 80, 0.0, 4.0, 0.0, 4.0, 1, 0.0, 4, 1, 2, "C", 0, 4)]
        + _fig("a", 0.5, ps=high_ps)
        + _fig("b", 4.5, ps=high_ps)
        + _fig("c", 8.5, ps=high_ps)
    )
    inc_o = compute_repeat_writing_inconsistency(ScoreResult(g4, 0, "major", oct_notes, []))
    assert inc_o["octave_inconsistent"] >= 1
    assert inc_o["any_inconsistent"] >= 1


def test_beat_metre_incomplete_transition_bar_and_bar_start_quarters(tmp_path: Path) -> None:
    """DP incomplete-bar cross-grouping transition preserves clean shortened bar + bar_start_quarters MusicXML sync."""
    from scorer.m2.beat_metre_nnx import refine_grid_with_beat_metre
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.vocab import NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID
    from scorer.musicxml import export_musicxml, validate_musicxml
    from scorer.types import NoteEvent, QuantizedNote, ScoreResult

    # 8 bars of 4/4 (32 beats) + 1 shortened 2-beat cadence bar (beats 32..34) + 8 bars of 3/4 (24 beats) = 58 beats
    n_b = 58
    beats_sec = [0.5 * i for i in range(n_b)]
    g4 = PULSE_GROUPING_TO_ID["4-sim"]
    g3 = PULSE_GROUPING_TO_ID["3-sim"]
    w44 = WRITTEN_TS_TO_ID["4/4"]
    w34 = WRITTEN_TS_TO_ID["3/4"]

    true_dbs = list(range(0, 32, 4)) + [32] + list(range(34, n_b, 3))
    inc_grid = BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=list(range(0, n_b, 4)),
        metre_segments=[MetreSegment(0, len(list(range(0, n_b, 4))), g4, w44, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )

    db_p = np.full((n_b,), 0.02, dtype=np.float32)
    db_p[true_dbs] = 0.96
    db_lg = np.log(db_p / (1.0 - db_p))
    grp_lg = np.full((n_b, NUM_PULSE_GROUPINGS), -6.0, dtype=np.float32)
    grp_lg[:34, g4] = 5.0
    grp_lg[34:, g3] = 5.0
    wts_lg = np.full((n_b, NUM_WRITTEN_TS), -6.0, dtype=np.float32)
    wts_lg[:34, w44] = 5.0
    wts_lg[34:, w34] = 5.0
    oct_lg = np.tile(np.array([-5.0, 5.0, -5.0], dtype=np.float32), (n_b, 1))
    bm_preds = {
        "downbeat_logits": db_lg,
        "downbeat_probs": db_p,
        "grouping_logits": grp_lg,
        "grouping_probs": np.exp(grp_lg - np.max(grp_lg, axis=-1, keepdims=True)),
        "written_ts_logits": wts_lg,
        "written_ts_probs": np.exp(wts_lg - np.max(wts_lg, axis=-1, keepdims=True)),
        "octave_logits": oct_lg,
        "octave_probs": np.tile(np.array([0.01, 0.98, 0.01], dtype=np.float32), (n_b, 1)),
    }
    bm_preds["grouping_probs"] /= np.sum(bm_preds["grouping_probs"], axis=-1, keepdims=True)
    bm_preds["written_ts_probs"] /= np.sum(bm_preds["written_ts_probs"], axis=-1, keepdims=True)

    # M1 strong ts_change peak at beat 34
    n_tok = int(round(beats_sec[-1] * 25.0)) + 16
    ts_chg = np.zeros((n_tok,), dtype=np.float32)
    tok34 = int(round(beats_sec[34] * 25.0))
    ts_chg[max(0, tok34 - 2) : min(n_tok, tok34 + 3)] = 0.85
    m1_preds = {"ts_change_probs": ts_chg}

    ref_inf = refine_grid_with_beat_metre(
        inc_grid, bm_preds, m1_preds=m1_preds, incomplete_bar_switch_cost=1e6
    )
    assert ref_inf.downbeat_indices != true_dbs

    ref_ok = refine_grid_with_beat_metre(inc_grid, bm_preds, m1_preds=m1_preds)
    assert ref_ok.downbeat_indices == true_dbs
    assert [(s.start_bar, s.end_bar, s.time_signature.label) for s in ref_ok.metre_segments] == [
        (0, 9, "4/4"),
        (9, 17, "3/4"),
    ]

    bar_start_quarters = [float(ref_ok.beat_to_quarter(float(db))) for db in ref_ok.downbeat_indices]
    assert len(bar_start_quarters) == len(true_dbs)
    qnotes = [
        QuantizedNote("n0", 60, 0.0, 0.5, 80, 0.0, 1.0, 0.0, 1.0, 1, 0.0, 4, 1, 1, "C", 0, 4),
        QuantizedNote("n_short", 64, 16.0, 16.5, 80, 32.0, 2.0, 32.0, 2.0, 9, 0.0, 4, 1, 1, "E", 0, 4),
        QuantizedNote("n_34", 67, 17.0, 17.5, 80, 34.0, 3.0, 34.0, 3.0, 10, 0.0, 4, 1, 1, "G", 0, 4),
    ]
    res = ScoreResult(
        ref_ok.to_legacy_beat_grid(),
        0,
        "major",
        qnotes,
        [],
        metadata={
            "metre_segments": ref_ok.measure_time_signatures(),
            "metre_qpb_segments": [(s.start_bar, s.end_bar, s.quarters_per_beat) for s in ref_ok.metre_segments],
            "bar_start_quarters": bar_start_quarters,
            "pickup_quarters": 0.0,
        },
    )
    xml_path = tmp_path / "incomplete_bar_sync.xml"
    export_musicxml(res, xml_path)
    val_rep = validate_musicxml(xml_path)
    assert val_rep["valid"], f"validate_musicxml failed: {val_rep}"
    xml_s = xml_path.read_text(encoding="utf-8")
    assert '<measure number="9"' in xml_s and '<beats>2</beats>' in xml_s and '<beats>3</beats>' in xml_s


def test_refine_metre_boundaries_locally_compound_simple() -> None:
    """Local note onset-grid refinement fixes smeared compound<->simple boundary (eighths and compound 16ths)."""
    from scorer.m2.beat_metre_nnx import refine_grid_with_beat_metre
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.vocab import NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID
    from scorer.types import NoteEvent

    g2c = PULSE_GROUPING_TO_ID["2-cmp"]
    g4s = PULSE_GROUPING_TO_ID["4-sim"]
    w68 = WRITTEN_TS_TO_ID["6/8"]
    w44 = WRITTEN_TS_TO_ID["4/4"]

    # 8 bars of 6/8 (0.9s/beat, 16 beats) -> 8 bars of 4/4 (0.45s/beat, 32 beats)
    beats_sec: List[float] = []
    t = 0.0
    for _ in range(16):
        beats_sec.append(t)
        t += 0.90
    for _ in range(32):
        beats_sec.append(t)
        t += 0.45
    n_b = len(beats_sec)
    true_dbs = list(range(0, 16, 2)) + list(range(16, n_b, 4))

    for sub_pattern, is_sextuplet in [([0.0, 1.0 / 3.0, 2.0 / 3.0], False), ([0.0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6], True)]:
        notes: List[NoteEvent] = []
        nid = 0
        for b in range(n_b):
            ibi = 0.90 if b < 16 else 0.45
            subs = sub_pattern if b < 16 else ([0.0, 0.5] if is_sextuplet else [0.0, 0.25, 0.5, 0.75])
            for phi in subs:
                on = beats_sec[b] + phi * ibi
                pitch = 48 if (b < 16 and abs(phi) < 1e-6) else 72
                notes.append(NoteEvent(on, on + 0.1, pitch, 80, note_id=f"n{nid}"))
                nid += 1

        # Deliberately smear grouping_logits 1 bar early into bar 7 (beats 14..16 = 4-sim slight pref)
        db_p = np.full((n_b,), 0.02, dtype=np.float32)
        db_p[true_dbs] = 0.95
        grp_lg = np.full((n_b, NUM_PULSE_GROUPINGS), -6.0, dtype=np.float32)
        grp_lg[:12, g2c] = 5.0
        grp_lg[12:16, g2c] = 0.2
        grp_lg[12:16, g4s] = 0.6  # Smeared early across beats 12..16!
        grp_lg[16:, g4s] = 5.0
        wts_lg = np.full((n_b, NUM_WRITTEN_TS), -6.0, dtype=np.float32)
        wts_lg[:16, w68] = 5.0
        wts_lg[16:, w44] = 5.0
        bm_preds = {
            "downbeat_logits": np.log(db_p / (1.0 - db_p)),
            "downbeat_probs": db_p,
            "grouping_logits": grp_lg,
            "grouping_probs": np.exp(grp_lg - np.max(grp_lg, axis=-1, keepdims=True)),
            "written_ts_logits": wts_lg,
            "written_ts_probs": np.exp(wts_lg - np.max(wts_lg, axis=-1, keepdims=True)),
            "octave_logits": np.tile(np.array([-5.0, 5.0, -5.0], dtype=np.float32), (n_b, 1)),
            "octave_probs": np.tile(np.array([0.01, 0.98, 0.01], dtype=np.float32), (n_b, 1)),
        }
        bm_preds["grouping_probs"] /= np.sum(bm_preds["grouping_probs"], axis=-1, keepdims=True)
        bm_preds["written_ts_probs"] /= np.sum(bm_preds["written_ts_probs"], axis=-1, keepdims=True)

        inc_grid = BeatGridV2(
            beats_sec=beats_sec,
            downbeat_indices=true_dbs,
            metre_segments=[MetreSegment(0, 6, g2c, w68, 1.5), MetreSegment(6, len(true_dbs), g4s, w44, 1.0)],
            pickup_beats=0,
            tempo_bpm_median=120.0,
        )
        # Note-assisted local boundary refinement recovers beat 16 (bar 8)
        ref_notes = refine_grid_with_beat_metre(inc_grid, bm_preds, notes=notes)
        segs_n = [(s.start_bar, s.end_bar, s.time_signature.label) for s in ref_notes.metre_segments]
        assert segs_n == [(0, 8, "6/8"), (8, 16, "4/4")], f"Expected boundary at bar 8 (is_sextuplet={is_sextuplet}), got {segs_n}"


def test_export_nnx_refiner_defaults_includes_step4_scalars() -> None:
    """Export refiner defaults stays JSON-serializable and includes Step 4 + conditional decoder knobs."""
    import json as _json
    from scorer.m2.export_nnx import _extract_beat_metre_refiner_defaults

    d = _extract_beat_metre_refiner_defaults()
    assert "incomplete_bar_switch_cost" in d
    assert "local_boundary_max_shift_bars" in d
    assert d["wts_rel_weight"] == 0.5
    assert d["joint_wts_change_frac"] == 0.25
    assert "notes" not in d
    _json.dumps(d)

    d_over = _extract_beat_metre_refiner_defaults(
        {"refiner_config": {"wts_rel_weight": 0.4, "joint_wts_change_frac": 0.3}}
    )
    assert d_over["wts_rel_weight"] == 0.4
    assert d_over["joint_wts_change_frac"] == 0.3


def test_train_beat_metre_es_reward_and_head_step() -> None:
    """Smoke-test ES sequence reward, trunk-head stitch equivalence, and head-only ES step keeping octave_head frozen."""
    from flax import nnx
    from scorer.m2.beat_metre_nnx import (
        BeatMetreConfig,
        BeatMetreTransformerNNX,
        _predict_beat_metre_from_feats,
    )
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.train_beat_metre_es import (
        apply_head_weights_numpy,
        apply_head_weights_to_model,
        centered_rank_utilities,
        compute_smooth_boundary_proximity,
        compute_trunk_hidden_stitched,
        evaluate_refined_grid_reward,
        extract_head_weights_dict,
        head_es_step,
    )
    from scorer.m2.vocab import PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID
    from scorer.types import TimeSignature

    # 1. Boundary proximity & reward tests
    beats_sec = [0.5 * i for i in range(16)]
    dbs = [0, 4, 8, 12]
    g4 = PULSE_GROUPING_TO_ID["4-sim"]
    g3 = PULSE_GROUPING_TO_ID["3-sim"]
    w44 = WRITTEN_TS_TO_ID["4/4"]
    w34 = WRITTEN_TS_TO_ID["3/4"]
    ref_ts_const = [(0.0, TimeSignature(4, 4), 4)]
    ref_ts_multi = [(0.0, TimeSignature(4, 4), 4), (4.0, TimeSignature(3, 4), 3)]
    ref_dbs = np.asarray([0.0, 2.0, 4.0, 6.0], dtype=np.float64)

    grid_exact = BeatGridV2(beats_sec, dbs, [MetreSegment(0, 2, g4, w44, 1.0), MetreSegment(2, 4, g3, w34, 1.0)], 0, 120.0)
    grid_shift = BeatGridV2(beats_sec, [0, 4, 9, 12], [MetreSegment(0, 2, g4, w44, 1.0), MetreSegment(2, 4, g3, w34, 1.0)], 0, 120.0)
    grid_split_const = BeatGridV2(beats_sec, dbs, [MetreSegment(0, 2, g4, w44, 1.0), MetreSegment(2, 4, g4, w44, 1.0)], 0, 120.0)
    grid_single = BeatGridV2(beats_sec, dbs, [MetreSegment(0, 4, g4, w44, 1.0)], 0, 120.0)

    assert compute_smooth_boundary_proximity(beats_sec, ref_ts_const, grid_single) is None
    assert compute_smooth_boundary_proximity(beats_sec, ref_ts_const, grid_split_const) == 0.0
    assert compute_smooth_boundary_proximity(beats_sec, ref_ts_multi, grid_exact) == pytest.approx(1.0)
    prox_shift = compute_smooth_boundary_proximity(beats_sec, ref_ts_multi, grid_shift)
    assert prox_shift is not None and 0.3 < prox_shift < 0.99

    m_const_clean = evaluate_refined_grid_reward("w", beats_sec, ref_dbs, ref_ts_const, grid_single)
    m_const_split = evaluate_refined_grid_reward("w", beats_sec, ref_dbs, ref_ts_const, grid_split_const)
    assert m_const_split.reward == pytest.approx(m_const_clean.reward - 0.03)

    # 2. Tiny model trunk-head equivalence + 1 synthetic ES step keeping octave_head frozen
    cfg = BeatMetreConfig(max_beats=32, feature_dim=48, d_model=16, num_heads=2, num_layers=1)
    model = BeatMetreTransformerNNX(cfg, rngs=nnx.Rngs(0))
    rng = np.random.default_rng(7)
    feats = rng.normal(0.0, 1.0, size=(20, 48)).astype(np.float32)

    full_pred = _predict_beat_metre_from_feats(model, feats, batch_size=2)
    h_st = compute_trunk_hidden_stitched(model, feats, batch_size=2)
    theta0 = extract_head_weights_dict(model)
    head_pred = apply_head_weights_numpy(h_st, theta0, full_pred["octave_probs"])

    assert float(np.max(np.abs(head_pred["downbeat_logits"] - full_pred["downbeat_logits"]))) < 1e-4
    assert float(np.max(np.abs(head_pred["grouping_logits"] - full_pred["grouping_logits"]))) < 1e-4
    assert float(np.max(np.abs(head_pred["written_ts_logits"] - full_pred["written_ts_logits"]))) < 1e-4

    # Remember original octave_head weights before ES update
    _, p_before, _ = nnx.split(model, nnx.Param, ...)
    pd_before = nnx.to_pure_dict(p_before)
    oct_k0 = np.asarray(pd_before["octave_head"]["kernel"], dtype=np.float32).copy()
    oct_b0 = np.asarray(pd_before["octave_head"]["bias"], dtype=np.float32).copy()

    adam_m = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta0.items()}
    adam_v = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta0.items()}
    noises = [{k: rng.normal(0.0, 1.0, size=v.shape).astype(np.float32) for k, v in theta0.items()} for _ in range(2)]
    theta1, drift = head_es_step(
        theta0,
        theta0,
        noises,
        plus_rewards=[0.8, 0.7],
        minus_rewards=[0.5, 0.6],
        adam_m=adam_m,
        adam_v=adam_v,
        step_idx=1,
        sigma=0.02,
        lr=0.01,
        l2_anchor=1e-3,
    )
    assert math.isfinite(drift) and drift > 0.0
    for k, arr in theta1.items():
        assert np.all(np.isfinite(arr))
        assert not np.array_equal(arr, theta0[k])

    updated_model = apply_head_weights_to_model(model, theta1)
    _, p_after, _ = nnx.split(updated_model, nnx.Param, ...)
    pd_after = nnx.to_pure_dict(p_after)
    np.testing.assert_array_equal(np.asarray(pd_after["octave_head"]["kernel"], dtype=np.float32), oct_k0)
    np.testing.assert_array_equal(np.asarray(pd_after["octave_head"]["bias"], dtype=np.float32), oct_b0)

    # 3. Tied ES rewards must yield exact equal rank utilities and zero gradient step
    np.testing.assert_allclose(centered_rank_utilities([0.5, 0.5, 0.5, 0.5]), np.zeros(4), atol=1e-12)
    u_tie = centered_rank_utilities([1.0, 2.0, 2.0, 4.0])
    assert u_tie[1] == pytest.approx(u_tie[2])
    assert u_tie[1] == pytest.approx(0.0)
    theta_tie, drift_tie = head_es_step(
        theta0,
        theta0,
        noises,
        plus_rewards=[0.75, 0.75],
        minus_rewards=[0.75, 0.75],
        adam_m={k: np.zeros_like(v, dtype=np.float64) for k, v in theta0.items()},
        adam_v={k: np.zeros_like(v, dtype=np.float64) for k, v in theta0.items()},
        step_idx=1,
        sigma=0.02,
        lr=0.01,
        l2_anchor=0.0,
    )
    assert drift_tie == 0.0
    for k in theta0:
        np.testing.assert_array_equal(theta_tie[k], theta0[k])




