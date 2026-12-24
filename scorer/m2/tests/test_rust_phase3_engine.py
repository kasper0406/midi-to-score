"""Phase 3 tests for `RuntimeConfig` v2, M1/M2 stitching & Pass-2 extras, native engraving pipeline, and `NativeSession`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from flax import nnx

from scorer import _native
from scorer.m2 import eval_m2
from scorer.m2.beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX, load_beat_metre_checkpoint
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.eval_m2 import (
    _build_runtime_config_v2,
    _grid_from_native,
    _resolve_reconciler_config,
    _resolve_rerank_config,
    _run_native_session_with_jax,
    _score_from_native_pipeline,
    _session_model_kwargs,
    score_piece_m2,
)
from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.rerank import CandidateRerankDiagnostic
from scorer.m2.train_model1 import load_model1_checkpoint, predict_piece_model1
from scorer.m2.train_model2 import (
    _build_dev_window_pass2_extra,
    _finalize_stitched_voice_log_probs,
    decode_piece_with_model2,
    load_model2_checkpoint,
    predict_piece_model2,
)
from scorer.m2.vocab import (
    BM_FEATURE_DIM_V4,
    M1_GLOBAL_DIM,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM_V7,
    M2_PASS2_DIM_V3,
    M2_PASS2_EXTRA_DIM_V4,
    M2_WINDOW_NOTES,
    NUM_ONSET_CLASSES,
)
from scorer.musicxml import _prepare_musicxml_render_bytes, validate_musicxml
from scorer.pitch import estimate_key_signature
from scorer.repeats import RepeatConfig, detect_repeat_sections
from scorer.silence import sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence
from scorer.types import NoteEvent, PedalInterval, PedalLine, QuantizedNote, ScoreResult, TimeSignature

REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46"
    "/scratch/rust_migration/fixtures/pipeline_golden"
)
_REPO_FIXTURE_DIR = REPO_ROOT / "fixtures" / "pipeline_golden"
FIXTURE_DIR = Path(
    os.environ.get(
        "M2S_PIPELINE_GOLDEN_DIR",
        str(_REPO_FIXTURE_DIR if _REPO_FIXTURE_DIR.is_dir() else _DEFAULT_FIXTURE_DIR),
    )
)
CKPT_M1 = REPO_ROOT / "scorer/results/m2/model1_v8_v040_run/model1_best.pkl"
CKPT_BM = REPO_ROOT / "scorer/results/m2/beat_metre_v5_run/beat_metre_best.pkl"
CKPT_M2 = REPO_ROOT / "scorer/results/m2/model2_v050_v3_run/model2_best.pkl"


def _make_sample_events(n_beats: int = 36, *, lead_sec: float = 1.5, bpm: float = 120.0):
    ibi = 60.0 / bpm
    notes = []
    pedals = []
    nid = 0
    for b in range(n_beats):
        t0 = lead_sec + b * ibi
        if b % 4 == 0:
            pedals.append(PedalInterval(t0 + 0.02, t0 + 3.7 * ibi, 1.0))
        notes.append(NoteEvent(t0, t0 + 0.8 * ibi, 48 if (b % 4 == 0) else 52, 84 if (b % 4 == 0) else 68, f"lh_{nid}"))
        nid += 1
        notes.append(NoteEvent(t0, t0 + 0.42 * ibi, 72 + (b % 7), 86, f"rh_{nid}"))
        nid += 1
        if b % 2 == 1:
            notes.append(NoteEvent(t0 + 0.5 * ibi, t0 + 0.9 * ibi, 76 + (b % 5), 74, f"rh_{nid}"))
            nid += 1
    return notes, pedals


def _make_tiny_models():
    m1 = SymbolicBeatTrackerNNX(
        Model1Config(
            input_dim=M1_INPUT_DIM_V7,
            d_model=16,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
            global_tokens=M1_GLOBAL_TOKENS,
            global_dim=M1_GLOBAL_DIM,
            cross_pos_dim=16,
        ),
        rngs=nnx.Rngs(11),
    )
    bm = BeatMetreTransformerNNX(
        BeatMetreConfig(
            feature_dim=BM_FEATURE_DIM_V4,
            d_model=16,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
        ),
        rngs=nnx.Rngs(22),
    )
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=16,
            full_window_voice_pointer=True,
            dropout_rate=0.0,
            enable_ottava_head=True,
            pass2_input_dim=M2_PASS2_DIM_V3,
            use_voice_rel_bias=True,
        ),
        rngs=nnx.Rngs(33),
    )
    return m1, bm, m2


def _golden_score_from_json(d: dict, *, title: str = "", composer: str = "") -> ScoreResult:
    g_raw = d["grid_v2"]
    g_v2 = BeatGridV2(
        beats_sec=list(g_raw["beats_sec"]),
        downbeat_indices=list(g_raw["downbeat_indices"]),
        metre_segments=[MetreSegment(**s) for s in g_raw["metre_segments"]],
        pickup_beats=int(g_raw["pickup_beats"]),
        tempo_bpm_median=float(g_raw["tempo_bpm_median"]),
    )
    sc_raw = d["score"]
    qnotes = [
        QuantizedNote(
            note_id=str(n["note_id"]),
            pitch=int(n["pitch"]),
            onset_sec=float(n["onset_sec"]),
            offset_sec=float(n["offset_sec"]),
            velocity=int(n["velocity"]),
            onset_beat=float(n["onset_beat"]),
            duration_beat=float(n["duration_beat"]),
            onset_quarter=float(n["onset_quarter"]),
            duration_quarter=float(n["duration_quarter"]),
            measure=int(n["measure"]),
            beat_in_measure=float(n["beat_in_measure"]),
            subdivision=int(n["subdivision"]),
            staff=int(n["staff"]),
            voice=int(n["voice"]),
            step=str(n["step"]),
            alter=int(n["alter"]),
            octave=int(n["octave"]),
            under_pedal=bool(n["under_pedal"]),
            is_grace=bool(n["is_grace"]),
        )
        for n in sc_raw["notes"]
    ]
    plines = [
        PedalLine(
            onset_beat=float(p["onset_beat"]),
            offset_beat=float(p["offset_beat"]),
            onset_quarter=float(p["onset_quarter"]),
            offset_quarter=float(p["offset_quarter"]),
        )
        for p in sc_raw["pedal_lines"]
    ]
    meta = dict(sc_raw.get("metadata", {}))
    if "metre_segments" in meta:
        meta["metre_segments"] = [
            (
                int(sb),
                int(eb),
                TimeSignature(int(ts["numerator"]), int(ts["denominator"]))
                if isinstance(ts, dict)
                else TimeSignature(int(ts[0]), int(ts[1])),
            )
            for sb, eb, ts in meta["metre_segments"]
        ]
    if "metre_qpb_segments" in meta:
        meta["metre_qpb_segments"] = [(int(sb), int(eb), float(q)) for sb, eb, q in meta["metre_qpb_segments"]]
    if "key_segments" in meta:
        meta["key_segments"] = [
            (int(sb), int(eb), int(kf), str(km)) for sb, eb, kf, km in meta["key_segments"]
        ]
    if "tempo_segments" in meta:
        meta["tempo_segments"] = [(int(sb), int(eb), float(bpm)) for sb, eb, bpm in meta["tempo_segments"]]
    meta.pop("repeat_map", None)
    raw_ott = meta.get("note_ottava_probs")
    ott_top = (
        {str(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in raw_ott.items()}
        if isinstance(raw_ott, dict)
        else None
    )
    return ScoreResult(
        beat_grid=g_v2.to_legacy_beat_grid(),
        key_fifths=int(sc_raw["key_fifths"]),
        key_mode=str(sc_raw["key_mode"]),
        notes=qnotes,
        pedal_lines=plines,
        title=title,
        composer=composer,
        metadata=meta,
        note_ottava_probs=ott_top,
    )


def test_runtime_config_v2_defaults_and_validation() -> None:
    """Verify `RuntimeConfig` v2 defaults, `#[serde(default)]` partial parsing, and validation rejections."""
    raw_json = _native.default_runtime_config_json()
    cfg = json.loads(raw_json)
    assert cfg["schema_version"] == 2
    assert cfg["engine_abi"] == 1
    assert cfg["model_bundle_id"] == "v0.5.0"
    assert set(cfg["models"].keys()) == {
        "model1_beat_tracker",
        "beat_metre_transformer",
        "model2_pass1",
        "model2_pass2",
    }
    m1_out = cfg["models"]["model1_beat_tracker"]["output_shapes"]
    assert m1_out["ibi_logits"][1] == 1536
    assert m1_out["phase_sc"] == [1, 1536, 2]
    assert cfg["feature_schema"]["model1_input_dim"] == M1_INPUT_DIM_V7
    assert cfg["feature_schema"]["model2_pass2_extra_dim"] == M2_PASS2_EXTRA_DIM_V4

    partial_canon = _native.validate_runtime_config_json(
        json.dumps({"offset_semantics": 1.0, "reconciler": {"beam_width": 16}})
    )
    parsed = json.loads(partial_canon)
    assert parsed["offset_semantics"] == 1.0
    assert parsed["reconciler"]["beam_width"] == 16
    assert parsed["rerank"]["max_windows"] == cfg["rerank"]["max_windows"]

    for bad_patch in (
        {"schema_version": 1},
        {"engine_abi": 2},
        {"model_bundle_id": "  "},
        {"offset_semantics": 1.25},
        {"reconciler": {"beam_width": 0}},
        {"feature_schema": {"model1_input_dim": 123}},
        {"model1": {"event_calib": {"event_temp": 0.0}}},
    ):
        with pytest.raises((ValueError, RuntimeError)):
            _native.validate_runtime_config_json(json.dumps(bad_patch))


def test_model1_model2_stitching_and_pass2_extra_native() -> None:
    """Verify multi-window Model 1/2 planning, Hann/triangular stitching, voice normalization, and Pass-2 extras."""
    m1, _bm, m2 = _make_tiny_models()
    notes, pedals = _make_sample_events(n_beats=44, lead_sec=0.35, bpm=120.0)
    # Long multi-window M1 sequence (>1536 frames -> 2+ overlapping Hann windows)
    x_long = np.zeros((2100, M1_INPUT_DIM_V7), dtype=np.float32)
    x_long[::25, 0] = 1.0
    m1_out = predict_piece_model1(
        m1,
        x_long,
        batch_size=2,
        event_temp=1.1,
        event_bias=np.array([0.0, 0.2, -0.1], dtype=np.float32),
    )
    assert m1_out["event_probs"].shape == (2100, 3)
    assert m1_out["grouping_logits"].shape[0] == (2100 + 1) // 2
    assert np.allclose(np.sum(m1_out["event_probs"], axis=-1), 1.0, atol=1e-5)

    # Multi-window M2 sequence (>512 notes -> overlapping Pass-1 & Pass-2 windows)
    long_notes = [
        NoteEvent(0.35 + 0.1 * i, 0.35 + 0.1 * i + 0.08, 48 + (i % 36), 75, f"ln_{i}")
        for i in range(620)
    ]
    beats = [0.35 + 0.5 * k for k in range(140)]
    grid = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=list(range(0, len(beats), 4)),
        metre_segments=[MetreSegment(0, (len(beats) + 3) // 4, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    res_m2 = predict_piece_model2(m2, long_notes, pedals, grid, batch_size=2)
    assert len(res_m2.notes) == len(long_notes)

    # Chunk invariance of _finalize_stitched_voice_log_probs and dev window Pass-2 extras
    rng = np.random.default_rng(7)
    acc_lb = rng.normal(size=(50, 32))
    w_lb = rng.uniform(0.1, 2.0, size=(50, 32))
    w_lb[0, :] = 0.0
    acc_sp = rng.normal(size=(50, 2))
    w_node = rng.uniform(0.2, 2.0, size=(50,))
    lb1, sp1 = _finalize_stitched_voice_log_probs(acc_lb, w_lb, acc_sp, w_node, chunk_rows=1024)
    lbc, spc = _finalize_stitched_voice_log_probs(acc_lb, w_lb, acc_sp, w_node, chunk_rows=7)
    assert np.allclose(lb1, lbc, atol=1e-6)
    assert np.allclose(sp1, spc, atol=1e-6)

    sub_n = long_notes[:64]
    ob_sub = np.arange(64, dtype=np.float64) * 0.25
    st_sub = np.array([1 if n.pitch < 60 else 0 for n in sub_n], dtype=np.int32)
    meta = (sub_n, pedals, 0.0, grid, grid, ob_sub, 0, "major", (long_notes[:96], np.arange(96, dtype=np.float64) * 0.25))
    ex_dev = _build_dev_window_pass2_extra(meta, ob_sub, st_sub, M2_PASS2_EXTRA_DIM_V4)
    assert ex_dev.shape == (M2_WINDOW_NOTES, M2_PASS2_EXTRA_DIM_V4)
    assert ex_dev.dtype == np.float32


def test_native_session_lifecycle_cancel_stale_id_and_reengrave(tmp_path: Path) -> None:
    """Verify `NativeSession` lifecycle, idempotent `next()`, stale `RequestId`, `cancel()`, and zero-model re-engraving."""
    m1, bm, m2 = _make_tiny_models()
    notes, pedals = _make_sample_events(n_beats=28, lead_sec=2.0, bpm=120.0)
    cfg_json = _build_runtime_config_v2(
        model1=m1,
        model1_extra={},
        model2=m2,
        model2_extra={"ottava": {"bias_8va": 0.1}},
        beat_metre_model=bm,
        beat_metre_extra={"refiner_config": {"boundary_bonus": 12.0}},
        reconciler_cfg=_resolve_reconciler_config(None, {}),
        rerank_cfg=_resolve_rerank_config(None),
        offset_semantics=0.0,
    )
    cfg_parsed = json.loads(cfg_json)
    assert cfg_parsed["ottava"]["bias_8va"] == pytest.approx(0.1)
    assert cfg_parsed["beat_metre_refiner"]["boundary_bonus"] == pytest.approx(12.0)

    eng = _native.NativeEngine(cfg_json)
    assert eng.schema_version == 2
    kw = _session_model_kwargs(
        model1=m1,
        beat_metre_model=bm,
        model2=m2,
        topk_rerank=1,
        title="Engine Test",
        composer="Unit",
        include_trim_silence=True,
    )
    kw["engrave_musicxml"] = True
    sess = eng.session_from_events(notes, pedals, **kw)

    # 1. next() is idempotent without advancing state; stale RequestId fails cleanly without breaking session
    req_a = sess.next()
    req_b = sess.next()
    assert isinstance(req_a, dict) and isinstance(req_b, dict)
    assert req_a["request_id"] == req_b["request_id"]
    assert req_a["model_kind"] == "model1"
    with pytest.raises((ValueError, RuntimeError)):
        sess.submit(
            int(req_a["request_id"]) + 777,
            {
                "event_logits": np.zeros((req_a["batch_size"], req_a["seq_len"], 3), dtype=np.float32),
                "ibi_logits": np.zeros((req_a["batch_size"], req_a["seq_len"], 49), dtype=np.float32),
                "phase_sc": np.zeros((req_a["batch_size"], req_a["seq_len"], 2), dtype=np.float32),
                "subframe": np.zeros((req_a["batch_size"], req_a["seq_len"]), dtype=np.float32),
                "grouping_logits": np.zeros((req_a["batch_size"], req_a["seq_len"] // 2, 10), dtype=np.float32),
                "written_ts_logits": np.zeros((req_a["batch_size"], req_a["seq_len"] // 2, 18), dtype=np.float32),
                "ts_change_logits": np.zeros((req_a["batch_size"], req_a["seq_len"] // 2), dtype=np.float32),
            },
        )
    assert sess.next()["request_id"] == req_a["request_id"]

    # 2. Complete session with real JAX/NNX models and check MusicXML + score_piece_m2 parity
    raw = _run_native_session_with_jax(sess, model1=m1, beat_metre_model=bm, model2=m2)
    assert sess.is_done() is True
    assert sess.next() is None
    with pytest.raises((ValueError, RuntimeError)):
        sess.take_result()

    res_sess = _score_from_native_pipeline(raw["score"])
    grid_sess = _grid_from_native(raw["grid_v2"])
    xml_sess = bytes(raw["musicxml_bytes"])

    res_api, grid_api = score_piece_m2(
        notes,
        pedals,
        model1=m1,
        model1_extra={},
        model2=m2,
        model2_extra={"ottava": {"bias_8va": 0.1}},
        beat_metre_model=bm,
        beat_metre_extra={"refiner_config": {"boundary_bonus": 12.0}},
        title="Engine Test",
        composer="Unit",
        use_rust=True,
    )
    assert res_sess.metadata["trim_offset_sec"] == pytest.approx(res_api.metadata["trim_offset_sec"])
    assert grid_sess.beats_sec == pytest.approx(grid_api.beats_sec, abs=1e-9)
    assert _prepare_musicxml_render_bytes(res_api) == xml_sess

    xml_path = tmp_path / "sess_out.musicxml"
    xml_path.write_bytes(xml_sess)
    assert validate_musicxml(xml_path)["valid"] is True

    # 3. Zero-model re-engraving (simplify="easy" & RepeatConfig) without re-running models
    easy_bytes, _ = eng.engrave_musicxml(res_sess, simplify="easy")
    easy_path = tmp_path / "easy.musicxml"
    easy_path.write_bytes(bytes(easy_bytes))
    assert validate_musicxml(easy_path)["valid"] is True
    assert easy_bytes == _prepare_musicxml_render_bytes(res_sess, simplify="easy")
    rm = detect_repeat_sections(res_sess, config=RepeatConfig())
    assert "folded" in rm

    # 4. session_decode_with_grid parity vs decode_piece_with_model2
    work_grid = _grid_from_native(raw["work_grid_v2"])
    dec_sess = eng.session_decode_with_grid(
        notes,
        pedals,
        work_grid,
        trim_offset_sec=0.0,
        model2_shared_encoder=False,
        model2_d_model=32,
        model2_full_window_voice_pointer=True,
        model2_extra_dim=33,
    )
    dec_raw = _run_native_session_with_jax(dec_sess, model2=m2)
    dec_score = _score_from_native_pipeline(dec_raw["score"])
    ref_score = decode_piece_with_model2(m2, notes, pedals, work_grid)
    assert len(dec_score.notes) == len(ref_score.notes)
    assert [(n.pitch, n.measure, n.staff, n.voice) for n in dec_score.notes] == [
        (n.pitch, n.measure, n.staff, n.voice) for n in ref_score.notes
    ]

    # 5. Cancellation transitions session permanently to cancelled
    canc_sess = eng.session_from_events(notes, pedals, **kw)
    assert isinstance(canc_sess.next(), dict)
    canc_sess.cancel()
    assert canc_sess.is_cancelled() is True
    assert canc_sess.next() == "cancelled"
    with pytest.raises((ValueError, RuntimeError)):
        canc_sess.take_result()


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 pipeline_golden fixtures unavailable in sandbox.")
@pytest.mark.parametrize("stem", ("synth_adversarial", "asap_shi05m_clean", "asap_shi05m_v050"))
def test_pipeline_golden_fixtures_native_session_and_musicxml(stem: str, tmp_path: Path) -> None:
    """Replay Phase 0 `pipeline_golden` fixtures through `NativeSession`, Pass-2 extra builders, and native engraving."""
    d = json.loads((FIXTURE_DIR / f"{stem}.json").read_text(encoding="utf-8"))
    npz = np.load(FIXTURE_DIR / f"{stem}_tensors.npz")
    gold_xml = (FIXTURE_DIR / f"{stem}.musicxml").read_bytes()

    notes = [NoteEvent(**n) for n in d["notes_in"]]
    pedals = [PedalInterval(**p) for p in d["pedals_in"]]
    trim_off = float(d["trim_offset_sec"])
    offset_sem = float(d["offset_semantics"])

    # 1. Native M1 & M2 Pass-1/Pass-2 tensor parity against frozen fixture NPZ
    ordered = sorted(sanitize_note_events(notes), key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    ordered_p = sorted(sanitize_pedal_intervals(pedals), key=lambda p: (p.onset_sec, p.offset_sec))
    work_notes, work_pedals, eff_trim = trim_performance_silence(ordered, ordered_p)
    assert eff_trim == pytest.approx(trim_off, abs=1e-9)
    m1_x = _native.features_encode_piece_frames(
        work_notes,
        work_pedals,
        offset_semantics=offset_sem,
        has_pedal_channel=True,
        total_duration_sec=None,
        include_cluster_periodicity=True,
    )
    assert np.allclose(m1_x, npz["m1_x"], atol=1e-5)
    m1_xg = _native.features_extract_global_context_frames(m1_x)
    assert np.allclose(m1_xg, npz["m1_xg"], atol=1e-5)

    wg_d = d["work_grid_v2"]
    gold_wg = BeatGridV2(
        beats_sec=list(wg_d["beats_sec"]),
        downbeat_indices=list(wg_d["downbeat_indices"]),
        metre_segments=[MetreSegment(**s) for s in wg_d["metre_segments"]],
        pickup_beats=int(wg_d["downbeat_indices"][0]) if wg_d["downbeat_indices"] else 0,
        tempo_bpm_median=float(d["grid_v2"]["tempo_bpm_median"]),
    )
    _starts, x1_w, mask_w, _p1_b = _native.m2_build_pass1_plan(
        work_notes,
        work_pedals,
        gold_wg,
        offset_semantics=offset_sem,
    )
    assert np.allclose(x1_w[0][:, :57], npz["m2_x1_w0"][:, :57], atol=1e-6)
    assert np.allclose(x1_w[0][:, 58:], npz["m2_x1_w0"][:, 58:], atol=1e-6)
    assert np.allclose(mask_w[0], npz["m2_mask_w0"], atol=1e-6)

    gold_notes = d["score"]["notes"]
    kf_init, km_init = estimate_key_signature(work_notes)
    cnt0 = min(M2_WINDOW_NOTES, len(work_notes))
    ex_w0 = _native.m2_build_pass2_extra_features(
        work_notes[:cnt0],
        gold_wg,
        np.array([float(n["onset_beat"]) for n in gold_notes[:cnt0]], dtype=np.float64),
        np.array([int(n["staff"]) - 1 for n in gold_notes[:cnt0]], dtype=np.int32),
        key_fifths=kf_init,
        key_mode=km_init,
        window_size=M2_WINDOW_NOTES,
        extra_dim=M2_PASS2_EXTRA_DIM_V4,
        pedals=work_pedals,
        offset_semantics=offset_sem,
    )
    assert np.allclose(ex_w0, npz["m2_x2_ex_w0"], atol=1e-5)

    # 2. Direct native engraving pipeline matches golden `.musicxml` byte-for-byte
    gold_score = _golden_score_from_json(d, title=stem, composer="")
    eng_base = _native.NativeEngine()
    native_xml, _ = eng_base.engrave_musicxml(gold_score)
    assert bytes(native_xml) == gold_xml
    assert _prepare_musicxml_render_bytes(gold_score) == gold_xml
    tmp_xml = tmp_path / f"{stem}.musicxml"
    tmp_xml.write_bytes(gold_xml)
    assert validate_musicxml(tmp_xml)["valid"] is True

    # 3. `infer_from_emissions` via `NativeSession` replays NPZ M1 emissions cleanly
    em_sess = eng_base.session_from_emissions(
        notes,
        pedals,
        {
            "event_probs": npz["m1_event_probs"],
            "ibi_probs": npz["m1_ibi_probs"],
            "grouping_logits": npz["m1_grouping_logits"],
            "written_ts_logits": npz["m1_written_ts_logits"],
            "ts_change_probs": npz["m1_ts_change_probs"],
            "subbeat_probs": npz["m1_subbeat_probs"],
            "subframe": npz["m1_subframe"],
            "phase_sc": npz["m1_phase_sc"],
            "timeline_origin_sec": np.asarray(trim_off, dtype=np.float64),
        },
        mode="grid_only",
        has_beat_metre=False,
        has_model2=False,
        topk_rerank=1,
    )
    em_raw = _run_native_session_with_jax(em_sess)
    assert len(_grid_from_native(em_raw["grid_v2"]).beats_sec) >= 2

    # 4. Full 16-stage `NativeEngine.session_from_events` replay when v0.4.0/v0.5.0 checkpoints are available
    if CKPT_M1.is_file() and CKPT_BM.is_file() and CKPT_M2.is_file():
        m1, m1_ex = load_model1_checkpoint(CKPT_M1)
        bm, bm_ex = load_beat_metre_checkpoint(CKPT_BM)
        m2, m2_ex = load_model2_checkpoint(CKPT_M2)
        cfg_json = _build_runtime_config_v2(
            model1=m1,
            model1_extra=m1_ex,
            model2=m2,
            model2_extra=m2_ex,
            beat_metre_model=bm,
            beat_metre_extra=bm_ex,
            reconciler_cfg=_resolve_reconciler_config(None, m1_ex),
            rerank_cfg=_resolve_rerank_config(None),
            offset_semantics=offset_sem,
        )
        eng_full = _native.NativeEngine(cfg_json)
        kw = _session_model_kwargs(
            model1=m1,
            beat_metre_model=bm,
            model2=m2,
            topk_rerank=1,
            title=stem,
            composer="",
            include_trim_silence=True,
        )
        kw["engrave_musicxml"] = True
        sess = eng_full.session_from_events(notes, pedals, **kw)
        raw = _run_native_session_with_jax(sess, model1=m1, beat_metre_model=bm, model2=m2)

        wg = _grid_from_native(raw["work_grid_v2"])
        g = _grid_from_native(raw["grid_v2"])
        sc = _score_from_native_pipeline(raw["score"])

        def _assert_matches_golden(wg_c, g_c, sc_c, xml_bytes, raw_wn, raw_wp):
            assert np.allclose(wg_c.beats_sec, d["work_grid_v2"]["beats_sec"], atol=1e-6)
            assert wg_c.downbeat_indices == d["work_grid_v2"]["downbeat_indices"]
            assert [
                (s.start_bar, s.end_bar, s.pulse_grouping_id, s.written_ts_id)
                for s in wg_c.metre_segments
            ] == [
                (s["start_bar"], s["end_bar"], s["pulse_grouping_id"], s["written_ts_id"])
                for s in d["work_grid_v2"]["metre_segments"]
            ]

            assert np.allclose(g_c.beats_sec, d["grid_v2"]["beats_sec"], atol=1e-6)
            assert g_c.downbeat_indices == d["grid_v2"]["downbeat_indices"]
            assert g_c.pickup_beats == d["grid_v2"]["pickup_beats"]
            assert g_c.tempo_bpm_median == pytest.approx(d["grid_v2"]["tempo_bpm_median"], abs=1e-5)

            assert sc_c.key_fifths == d["score"]["key_fifths"]
            assert sc_c.key_mode == d["score"]["key_mode"]
            assert len(sc_c.notes) == len(gold_notes)
            for q_est, q_gold in zip(sc_c.notes, gold_notes):
                assert (
                    q_est.note_id,
                    q_est.pitch,
                    q_est.velocity,
                    q_est.measure,
                    q_est.subdivision,
                    q_est.staff,
                    q_est.voice,
                    q_est.step,
                    q_est.alter,
                    q_est.octave,
                    q_est.under_pedal,
                    q_est.is_grace,
                ) == (
                    q_gold["note_id"],
                    q_gold["pitch"],
                    q_gold["velocity"],
                    q_gold["measure"],
                    q_gold["subdivision"],
                    q_gold["staff"],
                    q_gold["voice"],
                    q_gold["step"],
                    q_gold["alter"],
                    q_gold["octave"],
                    q_gold["under_pedal"],
                    q_gold["is_grace"],
                )
                assert q_est.onset_sec == pytest.approx(q_gold["onset_sec"], abs=1e-6)
                assert q_est.offset_sec == pytest.approx(q_gold["offset_sec"], abs=1e-6)
                assert q_est.onset_beat == pytest.approx(q_gold["onset_beat"], abs=1e-6)
                assert q_est.duration_beat == pytest.approx(q_gold["duration_beat"], abs=1e-6)

            assert xml_bytes == gold_xml

            # Also assert full 64-channel `m2_x1_w0` (including beat_confidences ch 57) matches NPZ
            wn_live = [NoteEvent(on, off, p, v, nid) for on, off, p, v, nid in raw_wn]
            wp_live = [PedalInterval(on, off, val) for on, off, val in raw_wp]
            _, x1_live, _, _ = _native.m2_build_pass1_plan(
                wn_live, wp_live, wg_c, offset_semantics=offset_sem
            )
            assert np.allclose(x1_live[0], npz["m2_x1_w0"], atol=1e-5)

        if wg.debug.get("qpb_scale_repaired") == 1.0:
            # Cycle 3A Pass-1 QPB scale repair upgrades asap_shi05m_clean from 2/2 to 4/4,
            # while the non-QPB path still matches the frozen v0.5.0 golden fixture byte-for-byte.
            assert stem == "asap_shi05m_clean"
            assert wg.time_signature.label == "4/4"
            assert wg.debug.get("qpb_scale_probe_ran") == 1.0
            assert wg.pickup_beats == 2
            assert wg.downbeat_indices == list(range(2, 107, 4))
            assert [
                (s.start_bar, s.end_bar, s.pulse_grouping_id, s.written_ts_id)
                for s in wg.metre_segments
            ] == [(0, 27, 2, 0)]
            assert np.allclose(wg.beats_sec, d["work_grid_v2"]["beats_sec"], atol=1e-6)
            assert g.downbeat_indices == list(range(2, 107, 4))
            assert sc.key_fifths == 0 and sc.key_mode == "major"
            assert len(sc.notes) == len(gold_notes)
            import hashlib

            c3a_digest = hashlib.sha256(
                json.dumps(
                    [
                        (
                            n.note_id,
                            n.pitch,
                            n.measure,
                            n.subdivision,
                            n.staff,
                            n.voice,
                            n.step,
                            n.alter,
                            n.octave,
                            round(n.onset_beat, 6),
                            round(n.duration_beat, 6),
                        )
                        for n in sc.notes
                    ]
                ).encode()
            ).hexdigest()[:16]
            assert c3a_digest == "4471b4a552a53f73"
            c3a_xml = tmp_path / f"{stem}_c3a.musicxml"
            c3a_xml.write_bytes(bytes(raw["musicxml_bytes"]))
            assert validate_musicxml(c3a_xml)["valid"] is True

            kw_grid = dict(kw)
            kw_grid["has_model2"] = False
            kw_grid["engrave_musicxml"] = False
            raw_g = _run_native_session_with_jax(
                eng_full.session_infer_grid(notes, pedals, **kw_grid),
                model1=m1,
                beat_metre_model=bm,
                model2=None,
            )
            wg_g = _grid_from_native(raw_g["work_grid_v2"])
            wn_g = [NoteEvent(on, off, p, v, nid) for on, off, p, v, nid in raw_g["work_notes"]]
            wp_g = [PedalInterval(on, off, val) for on, off, val in raw_g["work_pedals"]]
            m2_kw = {
                k: v
                for k, v in kw.items()
                if k
                in (
                    "model2_batch_size",
                    "model2_shared_encoder",
                    "model2_d_model",
                    "model2_full_window_voice_pointer",
                    "model2_voice_lookback",
                    "model2_extra_dim",
                    "engrave_musicxml",
                    "title",
                    "composer",
                )
            }
            raw_dec = _run_native_session_with_jax(
                eng_full.session_decode_with_grid(
                    wn_g,
                    wp_g,
                    wg_g,
                    tempo_reference_grid=None,
                    trim_offset_sec=float(raw_g["trim_offset_sec"]),
                    **m2_kw,
                ),
                model2=m2,
            )
            _assert_matches_golden(
                _grid_from_native(raw_dec["work_grid_v2"]),
                _grid_from_native(raw_dec["grid_v2"]),
                _score_from_native_pipeline(raw_dec["score"]),
                bytes(raw_dec["musicxml_bytes"]),
                raw_dec["work_notes"],
                raw_dec["work_pedals"],
            )
        else:
            _assert_matches_golden(
                wg,
                g,
                sc,
                bytes(raw["musicxml_bytes"]),
                raw["work_notes"],
                raw["work_pedals"],
            )


def test_engine_preserves_runtime_dims_shape_checks_ottava_rerank_and_clefs():
    notes, pedals = _make_sample_events(32)
    m1, bm, m2 = _make_tiny_models()

    # 1. RuntimeConfig-derived model1_global_tokens & model2_extra_dim are preserved when omitted
    cfg = json.loads(_native.default_runtime_config_json())
    cfg["feature_schema"]["model2_pass2_extra_dim"] = 33
    cfg["models"]["model1_beat_tracker"]["input_shapes"]["x_global"][1] = 96
    eng33 = _native.NativeEngine(json.dumps(cfg))
    sess33 = eng33.session_from_events(notes, pedals)
    req_m1 = sess33.next()
    assert req_m1["model_kind"] == "model1"
    assert req_m1["x_global"].shape[1] == 96

    # Reject malformed/undersized shape without losing pending_request, then retry cleanly
    with pytest.raises(ValueError, match="shape"):
        sess33.submit(
            req_m1["request_id"],
            {
                "event_logits": np.zeros((req_m1["batch_size"], req_m1["seq_len"], 4), dtype=np.float32),
                "ibi_logits": np.zeros((req_m1["batch_size"], req_m1["seq_len"], 56), dtype=np.float32),
                "phase_sc": np.zeros((req_m1["batch_size"], req_m1["seq_len"], 2), dtype=np.float32),
                "subframe": np.zeros((req_m1["batch_size"], req_m1["seq_len"]), dtype=np.float32),
                "grouping_logits": np.zeros((req_m1["batch_size"], req_m1["seq_len"] // 2, 10), dtype=np.float32),
                "written_ts_logits": np.zeros((req_m1["batch_size"], req_m1["seq_len"] // 2, 18), dtype=np.float32),
                "ts_change_logits": np.zeros((req_m1["batch_size"], req_m1["seq_len"] // 2), dtype=np.float32),
            },
        )
    req_retry = sess33.next()
    assert req_retry["request_id"] == req_m1["request_id"]

    # Check Pass-2 feature dim reflects configured extra_dim=33 + wider voice_logits rejected
    grid = eval_m2.infer_production_beatgrid(notes, pedals, model1=m1, beat_metre_model=bm)
    sess_p2 = eng33.session_decode_with_grid(notes, pedals, grid, model2_full_window_voice_pointer=False)
    req_p1 = sess_p2.next()
    assert req_p1["model_kind"] == "model2_pass1"
    bs1, sl1 = req_p1["batch_size"], req_p1["seq_len"]
    sess_p2.submit(
        req_p1["request_id"],
        {
            "onset_logits": np.zeros((bs1, sl1, NUM_ONSET_CLASSES), dtype=np.float32),
            "staff_logits": np.zeros((bs1, sl1, 2), dtype=np.float32),
            "scale_logits": np.zeros((bs1, 3), dtype=np.float32),
        },
    )
    req_p2 = sess_p2.next()
    assert req_p2["model_kind"] == "model2_pass2"
    assert req_p2["feature_dim"] == 64 + 33
    bs2 = req_p2["batch_size"]
    with pytest.raises(ValueError, match="shape"):
        sess_p2.submit(
            req_p2["request_id"],
            {
                "duration_logits": np.zeros((bs2, M2_WINDOW_NOTES, 16), dtype=np.float32),
                "voice_logits": np.zeros((bs2, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2), dtype=np.float32),
            },
        )
    assert sess_p2.next()["request_id"] == req_p2["request_id"]

    # 2. Checkpoint ottava config applies in BOTH session engraving & deferred export
    import jax.numpy as jnp
    from scorer.m2.vocab import DURATION_QUARTERS_VOCAB, NUM_DURATION_CLASSES

    orig_staff_bias = m2.pass1.staff_head.bias[...]
    orig_ott_bias = m2.pass2.ottava_head.bias[...] if m2.pass2.ottava_head is not None else None
    orig_dur_bias = m2.pass2.duration_head.bias[...]
    m2.pass1.staff_head.bias[...] = jnp.array([5.0, -5.0], dtype=jnp.float32)
    if m2.pass2.ottava_head is not None:
        m2.pass2.ottava_head.bias[...] = jnp.array([-5.0, 5.0, -5.0], dtype=jnp.float32)
    idx_2q = DURATION_QUARTERS_VOCAB.index(2.0)
    m2.pass2.duration_head.bias[...] = jnp.full((NUM_DURATION_CLASSES,), -5.0, dtype=jnp.float32).at[idx_2q].set(5.0)
    try:
        hi_notes = [
            NoteEvent(1.0 + i * 0.5, 1.45 + i * 0.5, 92 + (i % 3), 82, f"hi_{i}")
            for i in range(16)
        ]
        res_ott, _ = score_piece_m2(
            hi_notes,
            [],
            model1=m1,
            model1_extra={},
            model2=m2,
            model2_extra={"ottava": {"bias_8va": -100.0}},
            beat_metre_model=bm,
        )
        assert res_ott.metadata["ottava_config"]["bias_8va"] == pytest.approx(-100.0)
        xml_suppressed = _prepare_musicxml_render_bytes(res_ott).decode("utf-8")
        assert "<octave-shift" not in xml_suppressed
        res_def, _ = score_piece_m2(
            hi_notes,
            [],
            model1=m1,
            model1_extra={},
            model2=m2,
            beat_metre_model=bm,
        )
        assert "<octave-shift type=\"down\" size=\"8\"" in _prepare_musicxml_render_bytes(res_def).decode("utf-8")
    finally:
        m2.pass1.staff_head.bias[...] = orig_staff_bias
        m2.pass2.duration_head.bias[...] = orig_dur_bias
        if m2.pass2.ottava_head is not None and orig_ott_bias is not None:
            m2.pass2.ottava_head.bias[...] = orig_ott_bias

    # 3. infer_production_beatgrid(..., topk_rerank=2, return_aux=True) returns CandidateRerankDiagnostic objects
    _, aux_rr = eval_m2.infer_production_beatgrid(
        notes,
        pedals,
        model1=m1,
        model2=m2,
        beat_metre_model=bm,
        topk_rerank=2,
        return_aux=True,
    )
    if aux_rr["rerank_diagnostics"] is not None:
        assert all(isinstance(d, CandidateRerankDiagnostic) for d in aux_rr["rerank_diagnostics"])

    # 4. Native MusicXML engraving validates metadata["clef_segments"] strictly
    bad_clef_res = ScoreResult(
        beat_grid=res_def.beat_grid,
        key_fifths=res_def.key_fifths,
        key_mode=res_def.key_mode,
        notes=res_def.notes,
        pedal_lines=res_def.pedal_lines,
        metadata={**res_def.metadata, "clef_segments": "not_a_dict"},
    )
    with pytest.raises(ValueError):
        _prepare_musicxml_render_bytes(bad_clef_res)

    # 5. BeatMetre max_beats and Model2 shared_encoder contracts propagate accurately
    bm_256 = BeatMetreTransformerNNX(
        BeatMetreConfig(
            feature_dim=BM_FEATURE_DIM_V4,
            max_beats=256,
            d_model=16,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
        ),
        rngs=nnx.Rngs(23),
    )
    m2_shared = TwoPassNoteRefinerNNX(
        Model2Config(
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=16,
            full_window_voice_pointer=True,
            dropout_rate=0.0,
            shared_encoder=True,
            enable_ottava_head=False,
            pass2_input_dim=32 + 33,
            use_voice_rel_bias=True,
        ),
        rngs=nnx.Rngs(34),
    )
    shared_cfg = json.loads(
        _build_runtime_config_v2(
            model1=m1,
            beat_metre_model=bm_256,
            model2=m2_shared,
            reconciler_cfg=_resolve_reconciler_config(None, None),
            rerank_cfg=_resolve_rerank_config(None),
        )
    )
    assert shared_cfg["models"]["beat_metre_transformer"]["input_shapes"]["x"] == [1, 256, BM_FEATURE_DIM_V4]
    assert shared_cfg["models"]["beat_metre_transformer"]["output_shapes"]["downbeat_logits"] == [1, 256]
    assert shared_cfg["models"]["model2_pass1"]["output_shapes"]["hidden"] == [1, M2_WINDOW_NOTES, 32]
    assert shared_cfg["models"]["model2_pass2"]["input_shapes"]["x"] == [1, M2_WINDOW_NOTES, 32 + 33]
    assert "ottava_logits" not in shared_cfg["models"]["model2_pass2"]["output_names"]

    # 6. Native engraving accepts JSON-decoded list-valued segment metadata cleanly
    list_meta_res = ScoreResult(
        beat_grid=res_def.beat_grid,
        key_fifths=res_def.key_fifths,
        key_mode=res_def.key_mode,
        notes=res_def.notes,
        pedal_lines=res_def.pedal_lines,
        metadata={
            "metre_segments": [[0, 4, [4, 4]]],
            "metre_qpb_segments": [[0, 4, 1.0]],
            "key_segments": [[0, 4, 1, "major"]],
            "tempo_segments": [[0, 4, 96.0]],
        },
    )
    list_xml = _prepare_musicxml_render_bytes(list_meta_res).decode("utf-8")
    assert "<sound tempo=\"96\"" in list_xml
    assert "<fifths>1</fifths>" in list_xml


def test_session_model_kwargs_defaults_model1_batch_size_by_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_session_model_kwargs` picks batch_size=1 on CPU and 8 on non-CPU accelerators."""

    class _Dev:
        def __init__(self, platform: str) -> None:
            self.platform = platform

    monkeypatch.setattr(eval_m2.jax, "devices", lambda: [_Dev("cpu")])
    assert _session_model_kwargs(include_trim_silence=True)["model1_batch_size"] == 1
    assert "model1_batch_size" not in _session_model_kwargs(include_trim_silence=False)

    monkeypatch.setattr(eval_m2.jax, "devices", lambda: [_Dev("gpu")])
    assert _session_model_kwargs(include_trim_silence=True)["model1_batch_size"] == 8

    def _boom():
        raise RuntimeError("backend init error")

    monkeypatch.setattr(eval_m2.jax, "devices", _boom)
    assert _session_model_kwargs(include_trim_silence=True)["model1_batch_size"] == 8


def test_cycle3a_rust_bar_phase_resync_qpb_helpers_and_native_session() -> None:
    """Verify Cycle 3A Python<->Rust bindings for bar-phase resync and Pass-1 QPB scale repair."""
    from scorer.m2.beat_metre_nnx import refine_grid_with_beat_metre
    from scorer.m2.vocab import NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID

    n_b = 88
    beats_sec = [i * 0.5 for i in range(n_b)]
    db_p = np.full((n_b,), 0.02, dtype=np.float32)
    for b in list(range(0, 48, 4)) + list(range(50, n_b, 4)):
        db_p[b] = 0.94
    grp_lg = np.full((n_b, NUM_PULSE_GROUPINGS), -6.0, dtype=np.float32)
    grp_lg[:, PULSE_GROUPING_TO_ID["4-sim"]] = 5.0
    wts_lg = np.full((n_b, NUM_WRITTEN_TS), -6.0, dtype=np.float32)
    wts_lg[:, WRITTEN_TS_TO_ID["4/4"]] = 5.0
    bm_preds = {
        "downbeat_logits": np.log(db_p / (1.0 - db_p)),
        "downbeat_probs": db_p,
        "grouping_logits": grp_lg,
        "written_ts_logits": wts_lg,
        "octave_probs": np.tile(np.array([0.01, 0.98, 0.01], dtype=np.float32), (n_b, 1)),
    }
    init_44 = BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=list(range(0, n_b, 4)),
        metre_segments=[MetreSegment(0, 22, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
    )
    g_resync = refine_grid_with_beat_metre(init_44, bm_preds)
    assert 50 in g_resync.downbeat_indices
    g_off = refine_grid_with_beat_metre(init_44, bm_preds, bar_phase_resync_cost=float("inf"))
    assert g_off.downbeat_indices == list(range(0, n_b, 4))

    # PyO3 QPB helpers
    assert _native.rhythm_detect_qpb_scale_direction([0.80, 0.15, 0.05]) == "half"
    assert _native.rhythm_detect_qpb_scale_direction([0.46, 0.08, 0.46]) is None
    g22 = BeatGridV2(
        beats_sec=[i * 0.5 for i in range(16)],
        downbeat_indices=list(range(0, 16, 2)),
        metre_segments=[MetreSegment(0, 8, PULSE_GROUPING_TO_ID["2-sim"], WRITTEN_TS_TO_ID["2/2"], 2.0)],
        tempo_bpm_median=120.0,
    )
    db_p22 = np.full((16,), 0.05, dtype=np.float32)
    db_p22[list(range(0, 16, 4))] = 0.95
    wts_22 = np.full((16, NUM_WRITTEN_TS), -2.0, dtype=np.float32)
    wts_22[:, WRITTEN_TS_TO_ID["2/2"]] = 2.0
    wts_22[:, WRITTEN_TS_TO_ID["4/4"]] = 2.5
    wts_22[:, WRITTEN_TS_TO_ID["2/4"]] = 2.5
    bm_22 = {"downbeat_probs": db_p22, "written_ts_logits": wts_22}
    cands = _native.rhythm_build_qpb_scale_candidates(g22, bm_22, "half")
    assert [tag for tag, _raw, _pres in cands] == ["2/2->4/4", "2/2->2/4"]
    sel = _native.rhythm_select_qpb_scale_candidate(
        g22,
        [0.80, 0.15, 0.05],
        [_grid_from_native(raw) for _tag, raw, _pres in cands],
        [tag for tag, _raw, _pres in cands],
        [pres for _tag, _raw, pres in cands],
        [[0.05, 0.90, 0.05], [0.05, 0.90, 0.05]],
        bm_22,
    )
    assert sel is not None
    sel_grid = _grid_from_native(sel[0])
    assert sel_grid.time_signature.label == "4/4"
    assert sel[1][:3] == ("2/2", "4/4", "2/2->4/4")

    # Full NativeEngine lifecycle triggering RunQpbScaleRepairPass1 via Python bindings
    eng = _native.NativeEngine(_native.default_runtime_config_json())
    notes = [
        NoteEvent(i * 0.5, i * 0.5 + 0.4, 48 if (i % 4 == 0) else 60, 80, f"c3a_{i}")
        for i in range(32)
    ]
    sess = eng.session_from_events(notes, [], topk_rerank=1, trim_silence=False, engrave_musicxml=False)
    p1_full, qpb_batches = 0, 0
    while True:
        req = sess.next()
        if req is None or req == "cancelled":
            break
        mk = req["model_kind"]
        bs = int(req["batch_size"])
        sl = int(req["seq_len"])
        if mk == "model1":
            tw = sl // 2
            ev = np.zeros((bs, sl, 3), dtype=np.float32)
            ev[:, :, 0] = 4.0
            for f in range(0, sl, 25):
                ev[:, f, 0] = -4.0
                ev[:, f, 2 if ((f // 25) % 2 == 0) else 1] = 6.0
            ibi = np.full((bs, sl, 49), -6.0, dtype=np.float32)
            ibi[:, :, 20] = 6.0
            grp = np.full((bs, tw, NUM_PULSE_GROUPINGS), -4.0, dtype=np.float32)
            grp[:, :, PULSE_GROUPING_TO_ID["2-sim"]] = 4.0
            wts = np.full((bs, tw, NUM_WRITTEN_TS), -4.0, dtype=np.float32)
            wts[:, :, WRITTEN_TS_TO_ID["2/2"]] = 4.0
            sess.submit(req["request_id"], {
                "event_logits": ev,
                "ibi_logits": ibi,
                "phase_sc": np.zeros((bs, sl, 2), dtype=np.float32),
                "subframe": np.zeros((bs, sl), dtype=np.float32),
                "subbeat_logits": np.zeros((bs, sl), dtype=np.float32),
                "grouping_logits": grp,
                "written_ts_logits": wts,
                "ts_change_logits": np.full((bs, tw), -5.0, dtype=np.float32),
            })
        elif mk == "beat_metre":
            db = np.full((bs, sl), -4.0, dtype=np.float32)
            db[:, 0::2] = 2.5
            db[:, 0::4] = 4.5
            grp = np.full((bs, sl, NUM_PULSE_GROUPINGS), -4.0, dtype=np.float32)
            grp[:, :, PULSE_GROUPING_TO_ID["2-sim"]] = 4.5
            wts = np.full((bs, sl, NUM_WRITTEN_TS), -4.0, dtype=np.float32)
            wts[:, :, WRITTEN_TS_TO_ID["2/2"]] = 4.5
            wts[:, :, WRITTEN_TS_TO_ID["4/4"]] = 2.0
            oct_l = np.full((bs, sl, 3), -4.0, dtype=np.float32)
            oct_l[:, :, 1] = 4.0
            sess.submit(req["request_id"], {
                "downbeat_logits": db,
                "grouping_logits": grp,
                "written_ts_logits": wts,
                "octave_logits": oct_l,
            })
        elif mk == "model2_pass1":
            on = np.full((bs, sl, NUM_ONSET_CLASSES), -4.0, dtype=np.float32)
            on[:, :, 13] = 4.0
            sc = np.full((bs, 3), -4.0, dtype=np.float32)
            if bs > 1:
                qpb_batches += 1
                sc[0] = [4.0, 0.0, -2.0]
                sc[1:, 1] = 5.0
            else:
                p1_full += 1
                sc[:, :] = [4.0, 0.0, -2.0]
            sess.submit(req["request_id"], {
                "onset_logits": on,
                "staff_logits": np.zeros((bs, sl, 2), dtype=np.float32),
                "scale_logits": sc,
            })
        elif mk == "model2_pass2":
            dur = np.full((bs, sl, 25), -4.0, dtype=np.float32)
            dur[:, :, 10] = 4.0
            sess.submit(req["request_id"], {
                "duration_logits": dur,
                "voice_logits": np.zeros((bs, sl, M2_WINDOW_NOTES + 2), dtype=np.float32),
                "ottava_logits": np.zeros((bs, sl, 3), dtype=np.float32),
            })
    out = sess.take_result()
    out_grid = _grid_from_native(out["work_grid_v2"])
    assert qpb_batches == 1 and p1_full == 2
    assert out_grid.time_signature.label == "4/4"
    assert out_grid.debug.get("qpb_scale_repaired") == 1.0
